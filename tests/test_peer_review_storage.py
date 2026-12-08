"""Verify structured peer-review validation and storage without network access."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import requests

from src import comments
from src.comments import (
    ROLE_TAGS,
    Comment,
    CommentStorageError,
    PeerReview,
    SupabaseReviewStore,
    load_peer_reviews,
    save_comment,
    save_peer_review,
    supabase_store,
)
from src.scenarios import FAULT_SCENARIO


def _review(**overrides: Any) -> PeerReview:
    """Build a valid review with one or more modified test fields."""
    fields = {
        "reviewer_name": "İlqar Example",
        "role_tag": ROLE_TAGS[0],
        "affiliation_or_handle": "@orbit-lab",
        "preset_tested": FAULT_SCENARIO,
        "rating": 4,
        "comment": "RW1 kept residual momentum after the fault.",
    }
    return PeerReview(**(fields | overrides))


def _response(status: int, payload: object = None) -> requests.Response:
    """Construct a real response without contacting a server."""
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode("utf-8")
    response.encoding = "utf-8"
    return response


def test_local_fallback_keeps_legacy_and_structured_reviews(tmp_path: Path) -> None:
    """Missing one credential selects the existing JSON store and preserves earlier reviews."""
    store = supabase_store({"SUPABASE_KEY": "   "}, environ={"SUPABASE_URL": "https://example.invalid"})
    assert store is None
    path = tmp_path / "data" / "comments.json"
    assert load_peer_reviews(path, store=store) == []
    assert not path.exists()
    legacy = Comment("Dr Vega", "Faculty", "Earlier plain feedback", created_at="2025-12-06T12:00:00Z")
    review = _review(created_at="2026-12-06T13:00:00+01:00")
    save_comment(legacy, path)
    save_peer_review(review, path, store=store)
    save_peer_review(review, path, store=store)
    assert load_peer_reviews(path) == [review, legacy]
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0]["name"] == legacy.name
    assert saved[1]["reviewer_name"] == "İlqar Example"
    assert saved[1]["created_at"] == "2026-12-06T12:00:00+00:00"


def test_supabase_settings_prefer_secrets_and_accept_environment() -> None:
    """Resolve each credential, require both, and protect the key from repr."""
    store = supabase_store(
        {"SUPABASE_URL": " https://secret-origin.invalid/ "},
        environ={"SUPABASE_URL": "https://env-origin.invalid", "SUPABASE_KEY": "sb_publishable_env"},
    )
    assert store is not None
    assert store.endpoint == "https://secret-origin.invalid/rest/v1/peer_reviews"
    assert store.api_key == "sb_publishable_env"
    assert store.api_key not in repr(store)
    assert supabase_store(environ={"SUPABASE_KEY": "sb_publishable_env"}) is None


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("http://example.invalid", "sb_publishable_example"),
        ("https://example.invalid/rest/v1", "sb_publishable_example"),
        ("https://user:secret@example.invalid", "sb_publishable_example"),
        ("https://example.invalid", "sb_secret_example"),
    ],
)
def test_rejects_insecure_supabase_settings(url: str, key: str) -> None:
    """Reject unsafe key scopes and URLs before sending any public content."""
    with pytest.raises(ValueError):
        SupabaseReviewStore(url, key)


def test_supabase_fetches_and_posts_structured_reviews(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Use PostgREST fields, generated identity, bounded reads, and plain text rendering data."""
    store = SupabaseReviewStore("https://example.invalid", "sb_publishable_example")
    review = _review(comment="<b>Wheel speeds</b> recovered after the failure.")
    older = asdict(_review(created_at="2026-12-06T11:00:00Z")) | {"id": 2}
    newer = asdict(review) | {"id": 3, "created_at": "2026-12-06T12:00:00Z"}

    def get(url: str, **kwargs: Any) -> requests.Response:
        assert url == "https://example.invalid/rest/v1/peer_reviews"
        assert kwargs["headers"]["apikey"] == "sb_publishable_example"
        assert "Authorization" not in kwargs["headers"]
        assert kwargs["timeout"] > 0 and kwargs["allow_redirects"] is False
        assert kwargs["params"]["order"] == "created_at.desc,id.desc"
        assert kwargs["params"]["limit"] == comments.RECENT_LIMIT
        return _response(200, [older, {"id": 91}, newer])

    def post(url: str, **kwargs: Any) -> requests.Response:
        assert url == "https://example.invalid/rest/v1/peer_reviews"
        assert kwargs["headers"] == {
            "apikey": "sb_publishable_example", "Accept": "application/json", "Prefer": "return=minimal",
        }
        assert kwargs["timeout"] > 0 and kwargs["allow_redirects"] is False
        assert kwargs["json"] == {
            "reviewer_name": "İlqar Example",
            "role_tag": ROLE_TAGS[0],
            "affiliation_or_handle": "@orbit-lab",
            "preset_tested": FAULT_SCENARIO,
            "rating": 4,
            "comment": "Wheel speeds recovered after the failure.",
        }
        return _response(201)

    monkeypatch.setattr(comments.requests, "get", get)
    monkeypatch.setattr(comments.requests, "post", post)
    path = tmp_path / "comments.json"
    save_peer_review(review, path, store=store)
    loaded = load_peer_reviews(path, store=store)
    assert loaded == [PeerReview(**newer), PeerReview(**older)]
    assert not path.exists()


def test_unavailable_supabase_keeps_active_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Surface safe failures without retrying the insert or writing to a local file."""
    store = SupabaseReviewStore("https://example.invalid", "sb_publishable_example")
    path = tmp_path / "comments.json"
    calls = []

    def timeout(url: str, **_options: Any) -> requests.Response:
        calls.append(url)
        raise requests.Timeout("Internal HTTP diagnostics")

    monkeypatch.setattr(comments.requests, "get", timeout)
    monkeypatch.setattr(comments.requests, "post", timeout)
    with pytest.raises(CommentStorageError, match="load reviews"):
        load_peer_reviews(path, store=store)
    with pytest.raises(CommentStorageError, match="confirm whether"):
        save_peer_review(_review(), path, store=store)
    assert calls == [store.endpoint, store.endpoint]
    assert not path.exists()


def test_supabase_rejects_redirects_and_invalid_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail with safe errors on unexpected HTTP or JSON responses."""
    store = SupabaseReviewStore("https://example.invalid", "sb_publishable_example")
    monkeypatch.setattr(comments.requests, "get", lambda *_args, **_kwargs: _response(200, {"wrong": "shape"}))
    monkeypatch.setattr(comments.requests, "post", lambda *_args, **_kwargs: _response(302))
    with pytest.raises(CommentStorageError, match="invalid reviews response"):
        store.read_recent()
    with pytest.raises(CommentStorageError, match="could not save"):
        store.write(_review())


@pytest.mark.parametrize(
    "invalid_fields",
    [
        {"reviewer_name": "A"},
        {"reviewer_name": "X" * 81},
        {"reviewer_name": "El\u2028Vega"},
        {"affiliation_or_handle": "X" * 121},
        {"role_tag": "Former pilot"},
        {"preset_tested": "Other scenario"},
        {"preset_tested": [FAULT_SCENARIO]},
        {"rating": 0},
        {"rating": 6},
        {"rating": True},
        {"rating": 3.5},
        {"comment": "X" * 1001},
        {"comment": "Only\x00 once."},
        {"comment": "Answer \u202e embedded RTL override."},
        {"comment": "short <script>Text that cannot count toward the minimum.</script>"},
    ],
)
def test_peer_review_validates_required_fields(invalid_fields: dict[str, Any]) -> None:
    """Reject invalid values after extracting the actual public text."""
    with pytest.raises(ValueError):
        _review(**invalid_fields)


def test_peer_review_sanitizes_markup_and_preserves_technical_notation() -> None:
    """Strip presentation tags and active content while keeping technical prose."""
    entry = _review(
        reviewer_name=" <strong>İlqar Example</strong> ",
        affiliation_or_handle="<img src=x onerror=alert(1)>",
        comment=(
            "<svg><script>active</script><title>hidden</title></svg>"
            "&amp;lt;SCRipt&amp;gt;concealed&amp;lt;/SCRipt&amp;gt;"
            "<em>RMS ω</em> &lt; 0.5 deg.<br />Wheel 1 was coasting."
        ),
    )
    assert entry.reviewer_name == "İlqar Example"
    assert entry.affiliation_or_handle is None
    assert entry.comment == "RMS ω < 0.5 deg.\nWheel 1 was coasting."


@pytest.mark.parametrize(
    "suffix",
    [
        " <![broken]>",
        " <script type='text/javascript'",
        " &am<b>p;</b>lt;script&gt;concealed&lt;/script&gt;",
    ],
)
def test_peer_review_sanitizes_malformed_and_split_markup(suffix: str) -> None:
    """Never retain active markup reconstructed from tags or HTML entities."""
    review = _review(comment="Measurements look sound" + suffix)
    assert review.comment == "Measurements look sound"
    assert PeerReview(**asdict(review)) == review


def test_peer_review_accepts_length_bounds() -> None:
    """Accept the documented endpoints once input is sanitized."""
    minimum = _review(reviewer_name="AB", role_tag=ROLE_TAGS[-1], affiliation_or_handle="", comment="abcdefghij")
    maximum = _review(reviewer_name="X" * 80, affiliation_or_handle="X" * 120, comment="X" * 1000)
    assert len(minimum.reviewer_name) == 2 and minimum.affiliation_or_handle is None
    assert len(maximum.reviewer_name) == 80 and len(maximum.comment) == 1000
