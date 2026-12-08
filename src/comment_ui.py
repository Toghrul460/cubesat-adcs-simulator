"""Streamlit form and public thread for structured engineering reviews."""

from __future__ import annotations

from datetime import datetime
from time import monotonic

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from .comments import (
    AFFILIATION_MAX_LENGTH,
    NAME_MAX_LENGTH,
    REVIEW_MAX_LENGTH,
    ROLE_TAGS,
    Comment,
    CommentStorageError,
    PeerReview,
    SupabaseReviewStore,
    load_peer_reviews,
    save_peer_review,
    supabase_store,
)
from .scenarios import CUSTOM_SCENARIO, MISSION_SCENARIOS


_NAME = "engineering-review-name"
_ROLE = "engineering-review-role-tag"
_AFFILIATION = "engineering-review-affiliation"
_PRESET = "engineering-review-preset"
_ACTIVE_PRESET = "engineering-review-active-mission"
_RATING = "engineering-review-rating"
_FEEDBACK = "engineering-review-feedback"
_LAST_ATTEMPT = "engineering-review-last-attempt"
_NOTICE = "engineering-review-notice"
_DUPLICATE_WINDOW_S = 3.0
_ROLE_COLORS = dict(zip(ROLE_TAGS, ("blue", "violet", "green", "gray"), strict=True))


def _configured_store() -> SupabaseReviewStore | None:
    """Resolve Streamlit secrets first, with a normal environment fallback."""
    try:
        return supabase_store(st.secrets)
    except StreamlitSecretNotFoundError:
        return supabase_store()


def _review_content(review: PeerReview) -> tuple[str, str, str | None, str, int, str]:
    """Identify a submission by its validated content without its generated metadata."""
    return (
        review.reviewer_name, review.role_tag, review.affiliation_or_handle,
        review.preset_tested, review.rating, review.comment,
    )


def _clear_review_fields() -> None:
    """Reset the submitted fields while keeping the selected preset."""
    for key in (_NAME, _AFFILIATION, _FEEDBACK):
        st.session_state[key] = ""
    st.session_state[_ROLE] = st.session_state[_RATING] = None


def _submit_comment(store: SupabaseReviewStore | None) -> None:
    """Submit one validated review, suppress rapid repeats, and retain failed drafts."""
    state = st.session_state
    previous = state.get(_LAST_ATTEMPT)
    if previous is not None and previous[2] and monotonic() - previous[1] < _DUPLICATE_WINDOW_S:
        if not state.get(_NAME) and not state.get(_FEEDBACK):
            return
    try:
        draft = PeerReview(
            reviewer_name=state.get(_NAME, ""),
            role_tag=state.get(_ROLE),
            affiliation_or_handle=state.get(_AFFILIATION, ""),
            preset_tested=state.get(_PRESET),
            rating=state.get(_RATING),
            comment=state.get(_FEEDBACK, ""),
        )
    except ValueError as exc:
        state[_NOTICE] = (False, str(exc))
        return
    if previous is not None and _review_content(previous[0]) == _review_content(draft):
        old_draft, completed_at, posted = previous
        if monotonic() - completed_at < _DUPLICATE_WINDOW_S:
            if posted:
                _clear_review_fields()
                state[_NOTICE] = (True, "Review posted.")
            return
        if not posted:
            draft = old_draft
    state[_LAST_ATTEMPT] = (draft, monotonic(), False)
    try:
        save_peer_review(draft, store=store)
    except CommentStorageError:
        state[_LAST_ATTEMPT] = (draft, monotonic(), False)
        state[_NOTICE] = (
            False,
            "Could not confirm your review was saved. Your draft is still here. Check the latest reviews before retrying.",
        )
        return
    state[_LAST_ATTEMPT] = (draft, monotonic(), True)
    _clear_review_fields()
    state[_NOTICE] = (True, "Review posted.")


def _show_review(review: PeerReview | Comment) -> None:
    """Render new review metadata and older plain-text local comments."""
    with st.chat_message("user"):
        if isinstance(review, PeerReview):
            st.text(review.reviewer_name)
            if review.affiliation_or_handle:
                st.text(review.affiliation_or_handle)
            with st.container(horizontal=True):
                st.badge(review.role_tag, color=_ROLE_COLORS[review.role_tag])
                st.badge(review.preset_tested, color="gray")
                st.badge(f"{review.rating}/5 rigor", color="yellow", icon=":material/star:")
            body = review.comment
        else:
            st.text(f"{review.name} · {review.role}")
            body = review.feedback
        instant = datetime.fromisoformat(review.created_at)
        st.caption(instant.strftime("%Y-%m-%d %H:%M UTC"))
        st.text(body)


def show_comments(active_preset: str = CUSTOM_SCENARIO) -> None:
    """Display the anonymous review form and the latest public posts."""
    st.divider()
    st.subheader("Engineering Peer Review & Community Comments")
    st.caption("Comments are public. You can use a display name.")
    try:
        store = _configured_store()
    except ValueError:
        st.error("Comment storage is unavailable. The app owner can check its configuration.")
        return
    backend = "Cloud Database (Supabase)" if store is not None else "Local Session Storage"
    st.caption(f"Review storage · {backend}")
    state = st.session_state
    previous_preset = state.get(_ACTIVE_PRESET)
    if active_preset != previous_preset and state.get(_PRESET) in (None, previous_preset):
        state[_PRESET] = active_preset
    state[_ACTIVE_PRESET] = active_preset

    with st.form("engineering-review", enter_to_submit=False):
        name_column, role_column = st.columns(2)
        name_column.text_input("Reviewer Name", key=_NAME, max_chars=NAME_MAX_LENGTH)
        role_column.selectbox("Role / Background", ROLE_TAGS, key=_ROLE, index=None)
        affiliation_column, preset_column = st.columns(2)
        affiliation_column.text_input(
            "GitHub / LinkedIn / Institution (Optional)", key=_AFFILIATION, max_chars=AFFILIATION_MAX_LENGTH,
        )
        presets = tuple(MISSION_SCENARIOS)
        preset_column.selectbox(
            "Mission Preset Tested", presets, index=None, key=_PRESET,
        )
        st.radio("Technical Rigor Rating", (1, 2, 3, 4, 5), key=_RATING, index=None, horizontal=True)
        st.text_area("Engineering Review / Feedback", key=_FEEDBACK, max_chars=REVIEW_MAX_LENGTH)
        st.form_submit_button("Post review", on_click=_submit_comment, args=(store,))

    notice = st.session_state.pop(_NOTICE, None)
    if notice is not None:
        success, message = notice
        if success:
            st.success(message)
        else:
            st.error(message)

    try:
        reviews = load_peer_reviews(store=store)
    except CommentStorageError:
        st.warning("Could not load peer reviews. Please try again shortly.")
        return
    if not reviews:
        st.caption("No reviews yet.")
    for review in reviews:
        _show_review(review)
