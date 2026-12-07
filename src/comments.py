"""Store public engineering feedback in JSON or an optional PostgREST table."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import IO, Protocol
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID, uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl


COMMENTS_PATH = Path(__file__).resolve().parents[1] / "data" / "comments.json"
RECENT_LIMIT = 30
NAME_LIMIT = 60
ROLE_LIMIT = 80
FEEDBACK_LIMIT = 2000
_FIELDS = ("id", "name", "role", "feedback", "created_at")
_FILE_LOCK = Lock()


class CommentStorageError(RuntimeError):
    """A public comment could not be read or written."""


@dataclass(frozen=True)
class Comment:
    """One validated public comment and its server-assigned identity."""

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
        instant = datetime.fromisoformat(self.created_at)
        if instant.utcoffset() is None:
            raise ValueError("Comment timestamps require an explicit time zone.")
        object.__setattr__(self, "id", str(UUID(self.id)))
        object.__setattr__(self, "created_at", instant.astimezone(UTC).isoformat())


class CommentStore(Protocol):
    """The operations required by the review section's storage helpers."""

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


def _read_file(path: Path) -> list[Comment]:
    """Read an existing JSON snapshot or start with an empty list."""
    try:
        return _parse_comments(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return []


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
    """Load the most recent comments from the configured or default storage."""
    if store is not None:
        return store.read_recent()
    try:
        if not path.exists():
            return []
        with _lock_file(path):
            comments = _read_file(path)
        comments.sort(key=lambda comment: (comment.created_at, comment.id), reverse=True)
        return comments[:RECENT_LIMIT]
    except (OSError, ValueError) as exc:
        raise CommentStorageError("Could not read local comments.") from exc


def save_comment(comment: Comment, path: Path = COMMENTS_PATH, *, store: CommentStore | None = None) -> None:
    """Atomically append a comment, creating the data directory when required."""
    if store is not None:
        store.write(comment)
        return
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
    """Read and insert public fields through a PostgREST table endpoint."""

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
