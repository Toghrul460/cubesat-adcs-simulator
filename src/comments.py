"""Store structured public reviews in Supabase or the local JSON history."""

from __future__ import annotations

import json
import os
import re
from base64 import urlsafe_b64decode
from binascii import Error as Base64Error
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from email.message import Message
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import IO, Protocol
from unicodedata import category, normalize
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID, uuid4

import requests

from .scenarios import MISSION_SCENARIOS

if os.name == "nt":
    import msvcrt
else:
    import fcntl


COMMENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "comments.json"
RECENT_LIMIT = 30
NAME_LIMIT = 60
ROLE_LIMIT = 80
FEEDBACK_LIMIT = 2000
NAME_MAX_LENGTH = 80
AFFILIATION_MAX_LENGTH = 120
REVIEW_MAX_LENGTH = 1000
ROLE_TAGS = (
    "Aerospace / Control Systems Engineer",
    "Physics / Math Educator",
    "Engineering Student",
    "University Admissions / General Reviewer",
)
_FIELDS = ("id", "name", "role", "feedback", "created_at")
_REVIEW_FIELDS = ("reviewer_name", "role_tag", "affiliation_or_handle", "preset_tested", "rating", "comment")
_SUPPRESSED_HTML = frozenset({"script", "style", "iframe", "object", "svg", "template"})
_INCOMPLETE_MARKUP = re.compile(r"<(?:[!?]|/?[a-z][^\s<>]*(?:\s|/|>))", re.IGNORECASE)
_FILE_LOCK = Lock()
_HTTP_TIMEOUT_SECONDS = 4.0


class CommentStorageError(RuntimeError):
    """A public comment could not be read or written."""


@dataclass(frozen=True)
class Comment:
    """A comment stored by the original free-text review form."""

    name: str
    role: str
    feedback: str
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        """Trim public text and canonicalize the identifier and UTC timestamp."""
        for key, label, limit in (
            ("name", "Name", NAME_LIMIT),
            ("role", "Role or background", ROLE_LIMIT),
            ("feedback", "Technical feedback", FEEDBACK_LIMIT),
        ):
            value = getattr(self, key).strip()
            if not value:
                raise ValueError(f"{label} is required.")
            if len(value) > limit:
                raise ValueError(f"{label} must be at most {limit} characters.")
            if "\0" in value or (key != "feedback" and len(value.splitlines()) > 1):
                raise ValueError(f"{label} contains unsupported characters.")
            object.__setattr__(self, key, value)
        object.__setattr__(self, "id", str(UUID(self.id)))
        object.__setattr__(self, "created_at", _utc_timestamp(self.created_at))


def _utc_timestamp(value: str) -> str:
    """Normalize an ISO timestamp from storage to UTC."""
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None:
        raise ValueError("Comment timestamps require an explicit time zone.")
    return instant.astimezone(UTC).isoformat()


class _PlainTextParser(HTMLParser):
    """Discard presentation markup and the contents of active HTML elements."""

    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self._suppressed: list[str] = []

    def handle_data(self, data: str) -> None:
        if not self._suppressed:
            self.text.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SUPPRESSED_HTML:
            self._suppressed.append(tag)
        elif tag == "br" and not self._suppressed:
            self.text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._suppressed and tag == self._suppressed[-1]:
            self._suppressed.pop()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br" and not self._suppressed:
            self.text.append("\n")


def _plain_text(value: str, label: str, lower: int, upper: int, *, multiline: bool = False) -> str:
    """Sanitize text before applying length and control-character rules."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be text.")
    while True:
        parser = _PlainTextParser()
        try:
            parser.feed(unescape(value))
            parser.close()
        except AssertionError as exc:
            raise ValueError(f"{label} contains unsupported markup.") from exc
        sanitized = "".join(parser.text)
        if sanitized == value:
            break
        value = sanitized
    text = normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if _INCOMPLETE_MARKUP.search(text) or any(
        (category(char) in {"Cc", "Cf", "Cs"} and not (multiline and char in "\n\t"))
        or (not multiline and category(char) in {"Zl", "Zp"})
        for char in text
    ):
        raise ValueError(f"{label} contains unsupported characters or markup.")
    if not lower <= len(text) <= upper:
        raise ValueError(f"{label} must be between {lower} and {upper} characters.")
    return text


@dataclass(frozen=True)
class PeerReview:
    """A validated review with a local UUID or a Supabase-generated row ID."""

    reviewer_name: str
    role_tag: str
    affiliation_or_handle: str | None
    preset_tested: str
    rating: int
    comment: str
    id: str | int = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        """Validate the public profile, selected mission, and structured feedback."""
        name = _plain_text(self.reviewer_name, "Reviewer name", 2, NAME_MAX_LENGTH)
        affiliation = _plain_text(
            "" if self.affiliation_or_handle is None else self.affiliation_or_handle,
            "Affiliation", 0, AFFILIATION_MAX_LENGTH,
        )
        comment = _plain_text(self.comment, "Engineering feedback", 10, REVIEW_MAX_LENGTH, multiline=True)
        if self.role_tag not in ROLE_TAGS:
            raise ValueError("Select a role or background from the list.")
        if not isinstance(self.preset_tested, str) or self.preset_tested not in MISSION_SCENARIOS:
            raise ValueError("Select a mission preset from the list.")
        if type(self.rating) is not int or not 1 <= self.rating <= 5:
            raise ValueError("Select a technical rigor rating between 1 and 5.")
        if isinstance(self.id, str):
            object.__setattr__(self, "id", str(UUID(self.id)))
        elif type(self.id) is not int or self.id < 1:
            raise ValueError("Invalid review identifier.")
        object.__setattr__(self, "reviewer_name", name)
        object.__setattr__(self, "affiliation_or_handle", affiliation or None)
        object.__setattr__(self, "comment", comment)
        object.__setattr__(self, "created_at", _utc_timestamp(self.created_at))


ReviewEntry = Comment | PeerReview


class CommentStore(Protocol):
    """The operations supported by the original comment backends."""

    def read_recent(self) -> list[Comment]:
        """Read public comments in newest-first order."""

    def write(self, comment: Comment) -> None:
        """Persist the comment once per identifier."""


def _parse_comments(payload: object) -> list[Comment]:
    """Validate serialized records without accepting private or unrelated fields."""
    if not isinstance(payload, list):
        raise ValueError("Expected an array of comments.")
    comments: list[Comment] = []
    for record in payload:
        if not isinstance(record, dict):
            raise ValueError("Invalid comment record.")
        values: dict[str, str] = {}
        for key in _FIELDS:
            value = record.get(key)
            if not isinstance(value, str):
                raise ValueError("Invalid comment field.")
            values[key] = value
        comments.append(Comment(**values))
    return comments


def _parse_review(record: object) -> PeerReview:
    """Decode a structured row and validate it as public review content."""
    if not isinstance(record, dict):
        raise ValueError("Invalid review record.")
    try:
        return PeerReview(**{field: record[field] for field in (*_REVIEW_FIELDS, "id", "created_at")})
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid review field.") from exc


def _read_file(path: Path) -> list[ReviewEntry]:
    """Read an existing JSON snapshot or start with an empty list."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(payload, list):
        raise ValueError("Expected an array of reviews.")
    entries: list[ReviewEntry] = []
    for record in payload:
        if isinstance(record, dict) and "reviewer_name" in record:
            entries.append(_parse_review(record))
        else:
            entries.extend(_parse_comments([record]))
    return entries


@contextmanager
def _lock_file(path: Path) -> Iterator[None]:
    """Serialize local reads and writes across threads and server processes."""
    with _FILE_LOCK, path.with_suffix(".json.lock").open("a+b") as lock_file:
        descriptor = lock_file.fileno()
        if os.name == "nt":
            lock_file.seek(0)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(descriptor, fcntl.LOCK_UN)


def load_comments(path: Path = COMMENTS_PATH, *, store: CommentStore | None = None) -> list[Comment]:
    """Read legacy comments through the original public API."""
    if store is not None:
        return store.read_recent()
    return [entry for entry in _load_local(path) if isinstance(entry, Comment)][:RECENT_LIMIT]


def _load_local(path: Path) -> list[ReviewEntry]:
    """Load the local review history newest first under the existing lock."""
    try:
        if not path.exists():
            return []
        with _lock_file(path):
            comments = _read_file(path)
        comments.sort(key=lambda comment: (comment.created_at, str(comment.id)), reverse=True)
        return comments
    except (OSError, ValueError) as exc:
        raise CommentStorageError("Could not read local comments.") from exc


def save_comment(comment: Comment, path: Path = COMMENTS_PATH, *, store: CommentStore | None = None) -> None:
    """Write through the original legacy comment API."""
    if store is not None:
        store.write(comment)
        return
    _append_local(comment, path)


def _append_local(comment: ReviewEntry, path: Path) -> None:
    """Atomically append either review format under a process and thread lock."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock_file(path):
            comments = _read_file(path)
            if any(saved.id == comment.id for saved in comments):
                return
            comments.append(comment)
            temporary: Path | None = None
            try:
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=path.parent, prefix=".comments-", suffix=".tmp", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    json.dump([asdict(saved) for saved in comments], stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        raise CommentStorageError("Could not save the local comment.") from exc


class _NoRedirect(HTTPRedirectHandler):
    """Send comment data and credentials only to the configured table URL."""

    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: Message, newurl: str
    ) -> None:
        """Reject redirection by leaving it unhandled."""
        return None


@dataclass(frozen=True)
class PostgRESTCommentStore:
    """Compatibility adapter for the original PostgREST comment table."""

    endpoint: str
    api_key: str = field(default="", repr=False)
    bearer_token: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        """Require HTTPS and at least one explicit database credential."""
        url = urlsplit(self.endpoint)
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            raise ValueError("Comments endpoint must be a credential-free HTTPS URL.")
        if url.query or url.fragment or not url.path.strip("/"):
            raise ValueError("Comments endpoint must identify a table without query parameters.")
        if not (self.api_key or self.bearer_token):
            raise ValueError("Comments storage requires an API key or bearer token.")

    @classmethod
    def from_settings(cls, settings: Mapping[str, object]) -> PostgRESTCommentStore:
        """Create a backend from the optional Streamlit comments secrets section."""
        config: dict[str, str] = {}
        for key in ("endpoint", "api_key", "bearer_token"):
            value = settings.get(key, "")
            if not isinstance(value, str):
                raise ValueError("Comments storage settings must be strings.")
            config[key] = value.strip()
        return cls(**config)

    def _request(self, parameters: Mapping[str, str], comment: Comment | None = None) -> bytes:
        """Read a bounded response or insert one idempotent public record."""
        request = Request(f"{self.endpoint}?{urlencode(parameters)}", headers={"Accept": "application/json"})
        if self.api_key:
            request.add_header("apikey", self.api_key)
        if self.bearer_token:
            request.add_header("Authorization", f"Bearer {self.bearer_token}")
        if comment is not None:
            request.data = json.dumps(asdict(comment)).encode("utf-8")
            request.add_header("Content-Type", "application/json")
            request.add_header("Prefer", "resolution=ignore-duplicates,return=minimal")
        try:
            with build_opener(_NoRedirect).open(request, timeout=4.0) as response:
                limit = 1024 * 1024
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise CommentStorageError("The comments response exceeded its size limit.")
                return data
        except (OSError, ValueError) as exc:
            raise CommentStorageError("The comments database request failed.") from exc

    def read_recent(self) -> list[Comment]:
        """Read the newest public records from the configured table."""
        payload = self._request({
            "select": ",".join(_FIELDS),
            "order": "created_at.desc,id.desc",
            "limit": str(RECENT_LIMIT),
        })
        try:
            return _parse_comments(json.loads(payload))
        except ValueError as exc:
            raise CommentStorageError("The comments database returned invalid data.") from exc

    def write(self, comment: Comment) -> None:
        """Insert a comment using its UUID as the conflict target."""
        self._request({"on_conflict": "id"}, comment)


def _legacy_key_role(key: str) -> str | None:
    """Read the role claim only to choose the legacy JWT header transport."""
    parts = key.split(".")
    if len(parts) != 3:
        return None
    payload = parts[1]
    try:
        claims = json.loads(urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (Base64Error, ValueError):
        return None
    if isinstance(claims, dict) and isinstance(claims.get("role"), str):
        return claims["role"]
    return None


@dataclass(frozen=True)
class SupabaseReviewStore:
    """Read and insert structured reviews using the Supabase Data API."""

    project_url: str
    api_key: str = field(repr=False)

    def __post_init__(self) -> None:
        """Require an HTTPS Supabase project origin and a least-privilege key."""
        url = urlsplit(self.project_url)
        if (
            url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None
            or url.query or url.fragment or url.path not in ("", "/")
            or any(char.isspace() for char in self.project_url)
        ):
            raise ValueError("SUPABASE_URL must be the HTTPS project URL.")
        if (
            not self.api_key or any(not "!" <= char <= "~" for char in self.api_key)
            or self.api_key.startswith("sb_secret_") or _legacy_key_role(self.api_key) == "service_role"
        ):
            raise ValueError("SUPABASE_KEY must be a publishable or legacy anon key.")

    @property
    def endpoint(self) -> str:
        """Return the table endpoint for anonymous reads and inserts."""
        return f"{self.project_url.rstrip('/')}/rest/v1/peer_reviews"

    @property
    def _headers(self) -> dict[str, str]:
        """Use the API key header, with bearer transport for legacy anon JWTs."""
        headers = {"apikey": self.api_key, "Accept": "application/json"}
        if _legacy_key_role(self.api_key) == "anon":
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def read_recent(self) -> list[PeerReview]:
        """Fetch and validate the latest public rows in a bounded query."""
        try:
            response = requests.get(
                self.endpoint,
                params={
                    "select": ",".join(("id", "created_at", *_REVIEW_FIELDS)),
                    "order": "created_at.desc,id.desc",
                    "limit": RECENT_LIMIT,
                },
                headers=self._headers,
                timeout=_HTTP_TIMEOUT_SECONDS,
                allow_redirects=False,
            )
            if response.status_code not in (200, 206):
                raise CommentStorageError("Could not load reviews from Supabase.")
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise CommentStorageError("Could not load reviews from Supabase.") from exc
        if not isinstance(payload, list):
            raise CommentStorageError("Supabase returned an invalid reviews response.")

        reviews: list[PeerReview] = []
        for record in payload[:RECENT_LIMIT]:
            try:
                review = _parse_review(record)
            except ValueError:
                # A malformed public row must not hide otherwise valid reviews.
                continue
            if isinstance(review.id, int):
                reviews.append(review)
        return sorted(reviews, key=lambda review: (review.created_at, int(review.id)), reverse=True)

    def write(self, review: PeerReview) -> None:
        """Insert once, leaving the identity column and timestamp to PostgreSQL."""
        try:
            response = requests.post(
                self.endpoint,
                json={name: getattr(review, name) for name in _REVIEW_FIELDS},
                headers={**self._headers, "Prefer": "return=minimal"},
                timeout=_HTTP_TIMEOUT_SECONDS,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise CommentStorageError("Could not confirm whether Supabase saved the review.") from exc
        if not 200 <= response.status_code < 300:
            raise CommentStorageError("Supabase could not save the review.")


def supabase_store(
    secrets: Mapping[str, object] | None = None, *, environ: Mapping[str, str] | None = None,
) -> SupabaseReviewStore | None:
    """Choose Supabase only when its URL and key are both configured."""
    secrets = {} if secrets is None else secrets
    environ = os.environ if environ is None else environ

    def setting(name: str) -> str:
        value = secrets.get(name)
        return (value.strip() if isinstance(value, str) else "") or environ.get(name, "").strip()

    url = setting("SUPABASE_URL")
    key = setting("SUPABASE_KEY")
    return SupabaseReviewStore(url, key) if url and key else None


def load_peer_reviews(path: Path = COMMENTS_PATH, *, store: SupabaseReviewStore | None = None) -> list[ReviewEntry]:
    """Read newest-first reviews from the active store, including local legacy entries."""
    if store is None:
        return _load_local(path)[:RECENT_LIMIT]
    return list(store.read_recent())


def save_peer_review(
    review: PeerReview, path: Path = COMMENTS_PATH, *, store: SupabaseReviewStore | None = None,
) -> None:
    """Write to the selected store without silently falling back on a network error."""
    if store is None:
        _append_local(review, path)
    else:
        store.write(review)
