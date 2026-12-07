"""Streamlit form and public message thread for engineering feedback."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from .comments import (
    FEEDBACK_LIMIT,
    NAME_LIMIT,
    ROLE_LIMIT,
    Comment,
    CommentStorageError,
    CommentStore,
    PostgRESTCommentStore,
    load_comments,
    save_comment,
)


_NAME = "engineering-review-name"
_ROLE = "engineering-review-role"
_FEEDBACK = "engineering-review-feedback"
_LAST_DRAFT = "engineering-review-last-draft"
_NOTICE = "engineering-review-notice"


def _configured_store() -> CommentStore | None:
    """Use built-in local storage until remote database secrets are set."""
    try:
        settings = st.secrets.get("comments")
    except StreamlitSecretNotFoundError:
        return None
    if settings is None:
        return None
    if not isinstance(settings, Mapping):
        raise ValueError("Comments storage requires a secrets section.")
    return PostgRESTCommentStore.from_settings(settings)


def _submit_comment(store: CommentStore | None) -> None:
    """Submit one validated draft and retain it if storage must be retried."""
    try:
        draft = Comment(st.session_state[_NAME], st.session_state[_ROLE], st.session_state[_FEEDBACK])
    except ValueError as exc:
        st.session_state[_NOTICE] = (False, str(exc))
        return
    previous = st.session_state.get(_LAST_DRAFT)
    if previous is not None and (previous.name, previous.role, previous.feedback) == (
        draft.name, draft.role, draft.feedback
    ):
        draft = previous
    st.session_state[_LAST_DRAFT] = draft
    try:
        save_comment(draft, store=store)
    except CommentStorageError:
        st.session_state[_NOTICE] = (False, "Could not save your comment. Your draft is still in the form.")
        return
    for key in (_NAME, _ROLE, _FEEDBACK):
        st.session_state[key] = ""
    st.session_state[_NOTICE] = (True, "Comment posted.")


def show_comments() -> None:
    """Display the engineering comments form and the latest public posts."""
    st.divider()
    st.subheader("Engineering Peer Review & Community Comments")
    st.caption("Comments are public. You can use a display name.")
    try:
        store = _configured_store()
    except ValueError:
        st.error("Comment storage is unavailable. The app owner can check its configuration.")
        return

    with st.form("engineering-review", enter_to_submit=False):
        name_column, role_column = st.columns(2)
        name_column.text_input("Name", key=_NAME, max_chars=NAME_LIMIT)
        role_column.text_input(
            "Role / Background", key=_ROLE, max_chars=ROLE_LIMIT, placeholder="e.g. Student, Faculty, Engineer"
        )
        st.text_area("Technical Feedback / Question", key=_FEEDBACK, max_chars=FEEDBACK_LIMIT)
        st.form_submit_button("Post comment", on_click=_submit_comment, args=(store,))

    notice = st.session_state.pop(_NOTICE, None)
    if notice is not None:
        success, message = notice
        if success:
            st.success(message)
        else:
            st.error(message)

    try:
        comments = load_comments(store=store)
    except CommentStorageError:
        st.warning("Could not load community comments. Please try again shortly.")
        return
    if not comments:
        st.caption("No comments yet.")
    for comment in comments:
        with st.chat_message("user"):
            st.text(f"{comment.name} · {comment.role}")
            instant = datetime.fromisoformat(comment.created_at)
            st.caption(instant.strftime("%Y-%m-%d %H:%M UTC"))
            st.text(comment.feedback)
