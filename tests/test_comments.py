"""Exercise comment persistence and the optional database protocol offline."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import comment_ui, comments
from src.comments import Comment, CommentStorageError, PostgRESTCommentStore, load_comments, save_comment


def test_comments_create_utf8_file_and_preserve_plain_text(tmp_path: Path) -> None:
    """Create the JSON file lazily and round-trip technical characters as entered."""
    path = tmp_path / "data" / "comments.json"
    assert load_comments(path) == []
    assert not path.exists()
    entry = Comment("  Jules  ", "Faculty", "Check ω and <script>literal text</script>.")
    save_comment(entry, path)
    save_comment(entry, path)
    assert load_comments(path) == [entry]
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted[0]["name"] == "Jules"
    assert persisted[0]["feedback"] == "Check ω and <script>literal text</script>."
    assert persisted[0]["created_at"].endswith("+00:00")


def test_concurrent_writes_keep_all_comments_and_newest_order(tmp_path: Path) -> None:
    """Serialize concurrent app sessions and keep a bounded recent view."""
    path = tmp_path / "comments.json"
    entries = [
        Comment(f"Reviewer {index}", "Student", f"Question {index}", created_at=f"2026-01-01T00:00:{index:02}Z")
        for index in range(comments.RECENT_LIMIT + 3)
    ]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda comment: save_comment(comment, path), reversed(entries)))
    assert len(json.loads(path.read_text(encoding="utf-8"))) == len(entries)
    assert load_comments(path) == list(reversed(entries[-comments.RECENT_LIMIT :]))


def test_invalid_storage_is_preserved(tmp_path: Path) -> None:
    """Keep malformed existing data available for correction."""
    path = tmp_path / "comments.json"
    path.write_text("{broken json", encoding="utf-8")
    with pytest.raises(CommentStorageError):
        load_comments(path)
    with pytest.raises(CommentStorageError):
        save_comment(Comment("A", "Reviewer", "An observation"), path)
    assert path.read_text(encoding="utf-8") == "{broken json"


@pytest.mark.parametrize(
    ("name", "role", "feedback"),
    [(" ", "Student", "Opinion"), ("A", "Faculty", "x" * 2001), ("A", "Role\nAnother", "Demo")],
)
def test_comment_validation(name: str, role: str, feedback: str) -> None:
    """Reject blank, oversized, and malformed submissions."""
    with pytest.raises(ValueError):
        Comment(name, role, feedback)


def test_remote_store_uses_scoped_database_requests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Use specific columns, bounded reads, and idempotent inserts without network access."""
    entry = Comment("Alex", "Engineer", "How does unloading behave with one failed wheel?")
    received: list[Request] = []

    class FakeOpener:
        def open(self, request: Request, *, timeout: float) -> BytesIO:
            assert timeout == 4.0
            received.append(request)
            if request.get_method() == "POST":
                return BytesIO()
            assert received[0].data is not None
            return BytesIO(b"[" + received[0].data + b"]")

    monkeypatch.setattr(comments, "build_opener", lambda _handler: FakeOpener())
    store = PostgRESTCommentStore.from_settings({
        "endpoint": "https://example.invalid/rest/v1/mission_comments",
        "api_key": "fake-key",
        "bearer_token": "fake-token",
    })
    path = tmp_path / "comments.json"
    save_comment(entry, path, store=store)
    assert load_comments(path, store=store) == [entry]
    assert not path.exists()
    assert [request.get_method() for request in received] == ["POST", "GET"]
    assert received[0].get_header("Apikey") == "fake-key"
    assert received[0].get_header("Authorization") == "Bearer fake-token"
    assert received[0].get_header("Prefer") == "resolution=ignore-duplicates,return=minimal"
    assert parse_qs(urlsplit(received[0].full_url).query) == {"on_conflict": ["id"]}
    assert parse_qs(urlsplit(received[1].full_url).query) == {
        "select": ["id,name,role,feedback,created_at"],
        "order": ["created_at.desc,id.desc"],
        "limit": [str(comments.RECENT_LIMIT)],
    }
    assert "fake-key" not in repr(store)
    with pytest.raises(ValueError):
        PostgRESTCommentStore(endpoint="http://example.invalid/comments", api_key="fake-key")


def test_review_submit_reuses_id_when_storage_needs_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the draft after failure and clear it following a successful retry."""
    session = {
        comment_ui._NAME: "Alex",
        comment_ui._ROLE: "Student",
        comment_ui._FEEDBACK: "What is the pointing bandwidth?",
    }
    attempts: list[Comment] = []

    def save(comment: Comment, *, store: comments.CommentStore | None = None) -> None:
        assert store is None
        attempts.append(comment)
        if len(attempts) == 1:
            raise CommentStorageError("Test timeout")

    monkeypatch.setattr(comment_ui.st, "session_state", session)
    monkeypatch.setattr(comment_ui, "save_comment", save)
    comment_ui._submit_comment(None)
    assert session[comment_ui._NAME] == "Alex"
    assert session[comment_ui._NOTICE][0] is False
    comment_ui._submit_comment(None)
    assert attempts[0] == attempts[1]
    assert session[comment_ui._NOTICE][0] is True
    assert session[comment_ui._NAME] == session[comment_ui._ROLE] == session[comment_ui._FEEDBACK] == ""
