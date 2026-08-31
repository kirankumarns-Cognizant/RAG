"""
frontend/app.py
Streamlit RAG Chatbot frontend.

Features:
- Multi-file upload + folder ingestion
- Indexed source management
- Chat interface with citations
- Star rating feedback per response
- Chunking strategy control
- Per-error UI treatment (toast / modal / banner / inline)
"""

from __future__ import annotations

import os
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

import uuid
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

# ── Configuration ──────────────────────────────────────────────────────────────

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
HTTP_TIMEOUT = 300.0  # seconds (5 min — accounts for slow corporate proxy + multi-LLM-call agent loop)

# ── Page Setup ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State Init ─────────────────────────────────────────────────────────

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    # Each message: {role, content, sources, confidence, needs_clarification,
    #                clarification_question, rewritten_query, msg_id}
    st.session_state.messages = []

if "modal_errors" not in st.session_state:
    # Persistent modal-style errors shown at the top
    st.session_state.modal_errors = []

if "pending_feedback" not in st.session_state:
    # {msg_id: {answer, query, rewritten_query, sources, llm_provider}}
    st.session_state.pending_feedback = {}

if "feedback_submitted" not in st.session_state:
    st.session_state.feedback_submitted = set()

if "health_data" not in st.session_state:
    st.session_state.health_data = None

if "sources_list" not in st.session_state:
    st.session_state.sources_list = []

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "knowledge_domain" not in st.session_state:
    st.session_state.knowledge_domain = ""


# ── User Credentials ──────────────────────────────────────────────────────────

_USERS = {
    "user_payments": {"password": "pay@123", "domain": "payments", "label": "Payments"},
    "user_wealth":   {"password": "wealth@123", "domain": "wealth",   "label": "Wealth Management"},
}


# ── Login Page ────────────────────────────────────────────────────────────────

if not st.session_state.logged_in:
    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        st.markdown("## RAG Chatbot")
        st.markdown("Please log in to continue.")
        st.markdown("")

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)

        if submitted:
            user = _USERS.get(username)
            if user and user["password"] == password:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.knowledge_domain = user["domain"]
                st.rerun()
            else:
                st.error("Invalid username or password.")

    st.stop()


# ── API Helpers ───────────────────────────────────────────────────────────────

def _api_get(path: str) -> dict | None:
    """Make a GET request to the backend. Returns parsed JSON or None on error."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            resp = client.get(f"{BACKEND_URL}{path}")
            return resp.json()
    except httpx.ConnectError:
        _handle_error({"user_visible": True, "ui_treatment": "banner",
                       "user_message": f"Cannot connect to backend at {BACKEND_URL}. Is it running?"})
        return None
    except Exception as exc:
        _handle_error({"user_visible": True, "ui_treatment": "toast",
                       "user_message": f"API error: {exc}"})
        return None


def _api_post(path: str, **kwargs) -> dict | None:
    """Make a POST request to the backend. Returns parsed JSON or None on error."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            resp = client.post(f"{BACKEND_URL}{path}", **kwargs)
            data = resp.json()

            if isinstance(data, dict) and data.get("error"):
                _handle_error(data)
                return None

            return data
    except httpx.ConnectError:
        _handle_error({"user_visible": True, "ui_treatment": "banner",
                       "user_message": f"Cannot connect to backend at {BACKEND_URL}. Is it running?"})
        return None
    except Exception as exc:
        _handle_error({"user_visible": True, "ui_treatment": "toast",
                       "user_message": f"API error: {exc}"})
        return None


def _api_delete(path: str, json: dict | None = None) -> dict | None:
    """Make a DELETE request to the backend."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            resp = client.request("DELETE", f"{BACKEND_URL}{path}", json=json)
            data = resp.json()
            if isinstance(data, dict) and data.get("error"):
                _handle_error(data)
                return None
            return data
    except httpx.ConnectError:
        _handle_error({"user_visible": True, "ui_treatment": "banner",
                       "user_message": f"Cannot connect to backend at {BACKEND_URL}."})
        return None
    except Exception as exc:
        _handle_error({"user_visible": True, "ui_treatment": "toast",
                       "user_message": f"API error: {exc}"})
        return None


def _handle_error(error: dict) -> None:
    """
    Route an API error to the correct UI treatment.

    treatment  action
    ---------  ------
    toast      st.toast (transient, bottom-right)
    modal      st.error stored in session_state (shown at page top)
    banner     st.warning (full-width, shown immediately)
    inline     return for caller to render inside chat
    """
    if not error.get("user_visible", True):
        return

    treatment = error.get("ui_treatment", "toast")
    message = error.get("user_message", "An unexpected error occurred.")

    if treatment == "toast":
        st.toast(f"⚠️ {message}", icon="⚠️")
    elif treatment == "modal":
        st.session_state.modal_errors.append(message)
    elif treatment == "banner":
        st.warning(message)
    # "inline" is handled by the caller


def _refresh_sources() -> None:
    """Fetch the indexed sources for the logged-in user's domain."""
    domain = st.session_state.get("knowledge_domain", "")
    path = f"/api/ingest/sources?knowledge_domain={domain}" if domain else "/api/ingest/sources"
    data = _api_get(path)
    if data:
        st.session_state.sources_list = data.get("sources", [])


def _get_health() -> dict:
    """Fetch backend health data."""
    data = _api_get("/api/chat/health")
    if data:
        st.session_state.health_data = data
    return st.session_state.health_data or {}


# ── Modal errors at page top ──────────────────────────────────────────────────

for err_msg in st.session_state.modal_errors:
    st.error(f"**Configuration Error:** {err_msg}")

# Clear after display
st.session_state.modal_errors = []


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("RAG Chatbot")
    user_info = _USERS.get(st.session_state.username, {})
    st.markdown(f"**Logged in as:** {st.session_state.username}  \n**Domain:** {user_info.get('label', '')}")
    if st.button("Logout", use_container_width=True):
        for key in ["logged_in", "username", "knowledge_domain", "messages",
                    "pending_feedback", "feedback_submitted", "session_id"]:
            st.session_state.pop(key, None)
        st.rerun()
    st.markdown("---")

    # ── Document Ingestion ─────────────────────────────────────────────────────
    st.header("Document Ingestion")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "doc", "txt", "csv", "html", "htm", "md", "markdown"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, CSV, HTML, Markdown",
    )

    folder_path_input = st.text_input(
        "Or enter a folder path",
        placeholder="/path/to/your/documents",
        help="Server-side folder path to ingest all supported files from.",
    )

    chunking_strategy = st.selectbox(
        "Chunking Strategy",
        options=["auto", "semantic", "fixed"],
        index=0,
        help=(
            "auto: automatically detect best strategy per document\n"
            "semantic: sentence-aware chunking (best for prose)\n"
            "fixed: token-count-based chunking (best for tables/CSV)"
        ),
    )

    ingest_button = st.button("Ingest Documents", type="primary", use_container_width=True)

    if ingest_button:
        if not uploaded_files and not folder_path_input.strip():
            st.warning("Please upload files or specify a folder path.")
        else:
            ingest_results: list[dict] = []

            # ── Process uploaded files ─────────────────────────────────────────
            if uploaded_files:
                progress_bar = st.progress(0, text="Ingesting files…")
                total = len(uploaded_files)

                for i, uploaded_file in enumerate(uploaded_files):
                    progress_bar.progress(
                        (i) / total,
                        text=f"Processing {uploaded_file.name} ({i+1}/{total})…",
                    )
                    try:
                        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                            resp = client.post(
                                f"{BACKEND_URL}/api/ingest/file",
                                files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                                data={"knowledge_domain": st.session_state.knowledge_domain},
                            )
                            data = resp.json()

                        if data.get("error"):
                            _handle_error(data)
                            ingest_results.append({
                                "file": uploaded_file.name,
                                "status": "failed",
                                "message": data.get("user_message", "Failed"),
                            })
                        else:
                            predicted = data.get("predicted_domain", "unknown")
                            domain_match = (
                                predicted == "unknown" or
                                predicted == st.session_state.knowledge_domain
                            )
                            ingest_results.append({
                                "file": uploaded_file.name,
                                "status": "success",
                                "chunks": data.get("chunks_created", 0),
                                "strategy": data.get("strategy_used", "auto"),
                                "predicted_domain": predicted,
                                "domain_match": domain_match,
                            })
                    except Exception as exc:
                        ingest_results.append({
                            "file": uploaded_file.name,
                            "status": "failed",
                            "message": str(exc),
                        })

                progress_bar.progress(1.0, text="File ingestion complete!")

            # ── Process folder path ────────────────────────────────────────────
            if folder_path_input.strip():
                with st.spinner(f"Ingesting folder: {folder_path_input}…"):
                    data = _api_post(
                        "/api/ingest/folder",
                        json={"folder_path": folder_path_input.strip(), "knowledge_domain": st.session_state.knowledge_domain},
                    )
                if data:
                    for stat in data.get("per_file_stats", []):
                        predicted = stat.get("predicted_domain", "unknown")
                        domain_match = (
                            predicted == "unknown" or
                            predicted == st.session_state.knowledge_domain
                        )
                        ingest_results.append({
                            "file": Path(stat.get("file", "")).name,
                            "status": stat.get("status", "unknown"),
                            "chunks": stat.get("chunks_created", 0),
                            "strategy": stat.get("strategy_used", ""),
                            "message": stat.get("error", ""),
                            "predicted_domain": predicted,
                            "domain_match": domain_match,
                        })

            # ── Show results ───────────────────────────────────────────────────
            if ingest_results:
                success_count = sum(1 for r in ingest_results if r["status"] == "success")
                st.success(f"Ingested {success_count}/{len(ingest_results)} file(s) successfully.")
                with st.expander("Per-file details", expanded=len(ingest_results) <= 5):
                    for r in ingest_results:
                        if r["status"] == "success":
                            st.markdown(
                                f"✅ **{r['file']}** — "
                                f"{r.get('chunks', '?')} chunks ({r.get('strategy', '')})"
                            )
                            if not r.get("domain_match", True):
                                predicted = r.get("predicted_domain", "unknown")
                                user_domain = _USERS.get(st.session_state.username, {}).get("label", st.session_state.knowledge_domain)
                                st.warning(
                                    f"⚠️ **Domain mismatch:** `{r['file']}` appears to be a "
                                    f"**{predicted}** document, but you are logged in as a "
                                    f"**{user_domain}** user. The document was still indexed under "
                                    f"your domain. Please verify this is the correct document."
                                )
                        else:
                            st.markdown(
                                f"❌ **{r['file']}** — {r.get('message', 'failed')}"
                            )

            _refresh_sources()

    st.markdown("---")

    # ── Indexed Sources ────────────────────────────────────────────────────────
    st.subheader("Indexed Sources")

    if st.button("Refresh Sources", use_container_width=True):
        _refresh_sources()

    if not st.session_state.sources_list:
        _refresh_sources()

    if st.session_state.sources_list:
        for source in st.session_state.sources_list:
            col_src, col_del = st.columns([4, 1])
            with col_src:
                st.markdown(f"📄 `{Path(source).name}`", help=source)
            with col_del:
                if st.button("🗑", key=f"del_{source}", help=f"Remove {source}"):
                    result = _api_delete(
                        "/api/ingest/source",
                        json={"source_file": source, "knowledge_domain": st.session_state.knowledge_domain},
                    )
                    if result:
                        st.toast(
                            f"Removed {Path(source).name} "
                            f"({result.get('chunks_deleted', 0)} chunks)",
                            icon="✅",
                        )
                        _refresh_sources()
                        st.rerun()
    else:
        st.info("No documents indexed yet.")

    st.markdown("---")

    # ── Settings ───────────────────────────────────────────────────────────────
    st.subheader("Settings")

    health = _get_health()
    if health:
        llm_info = health.get("llm", {})
        llm_text = f"{llm_info.get('provider', 'unknown')} / {llm_info.get('model', 'unknown')}"
        st.markdown(f"**LLM:** `{llm_text}`")

        vs_info = health.get("vectorstore", {})
        if vs_info.get("status") == "ready":
            st.markdown(
                f"**Vector Store:** {vs_info.get('total_chunks', 0)} chunks, "
                f"{vs_info.get('source_count', 0)} sources"
            )
        else:
            st.markdown("**Vector Store:** ⚠️ not ready")

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_feedback = {}
        st.session_state.feedback_submitted = set()
        st.rerun()

    st.markdown("---")
    st.caption(f"Session: `{st.session_state.session_id[:8]}…`")


# ── Main Chat Area ────────────────────────────────────────────────────────────

st.title("RAG Chatbot")
st.markdown(
    "Ask questions about your uploaded documents. "
    "The assistant will retrieve relevant context and cite its sources."
)

# Display existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            # ── Sources expander ───────────────────────────────────────────────
            sources = msg.get("sources", [])
            if sources:
                with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
                    for src in sources:
                        idx = src.get("index", "?")
                        source_file = Path(src.get("source_file", "unknown")).name
                        page = src.get("page_number")
                        section = src.get("section")
                        score = src.get("rerank_score", 0.0)

                        location_parts = [f"`{source_file}`"]
                        if page:
                            location_parts.append(f"page {page}")
                        if section:
                            location_parts.append(f"§ {section}")
                        location = " · ".join(location_parts)

                        st.markdown(f"**[{idx}]** {location} *(score: {score:.3f})*")
                        st.markdown(
                            f"> {src.get('text', '')[:300]}{'...' if len(src.get('text','')) > 300 else ''}"
                        )
                        st.divider()

            # ── Confidence badge ───────────────────────────────────────────────
            confidence = msg.get("confidence", "medium")
            badge_color = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(confidence, "🟡")
            st.caption(f"{badge_color} Confidence: {confidence}")

            # ── Rewritten query notice ─────────────────────────────────────────
            rewritten = msg.get("rewritten_query", "")
            original = msg.get("original_query", "")
            if rewritten and original and rewritten != original:
                st.caption(f"🔄 Query was refined to: *{rewritten}*")

            # ── Clarification request ─────────────────────────────────────────
            if msg.get("needs_clarification") and msg.get("clarification_question"):
                st.info(f"❓ **Clarification needed:** {msg['clarification_question']}")

            # ── Feedback widget ────────────────────────────────────────────────
            msg_id = msg.get("msg_id")
            if msg_id and msg_id not in st.session_state.feedback_submitted:
                with st.expander("Rate this response", expanded=False):
                    star_options = ["⭐", "⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"]
                    rating_choice = st.radio(
                        "Your rating:",
                        options=star_options,
                        index=2,
                        horizontal=True,
                        key=f"rating_{msg_id}",
                        label_visibility="visible",
                    )
                    comment_text = st.text_area(
                        "Comment (optional):",
                        key=f"comment_{msg_id}",
                        height=68,
                        placeholder="What was helpful or unhelpful about this response?",
                    )
                    if st.button("Submit Feedback", key=f"fb_submit_{msg_id}"):
                        rating_value = star_options.index(rating_choice) + 1
                        pending = st.session_state.pending_feedback.get(msg_id, {})

                        health_data = st.session_state.health_data or {}
                        llm_provider = health_data.get("llm", {}).get("provider", "unknown")

                        payload = {
                            "session_id": st.session_state.session_id,
                            "query": pending.get("query", ""),
                            "rewritten_query": pending.get("rewritten_query"),
                            "answer": pending.get("answer", ""),
                            "retrieved_chunk_ids": [
                                str(s.get("id", s.get("index", "")))
                                for s in pending.get("sources", [])
                            ],
                            "rating": rating_value,
                            "comment": comment_text if comment_text.strip() else None,
                            "llm_provider": llm_provider,
                        }

                        result = _api_post("/api/feedback/submit", json=payload)
                        if result:
                            st.session_state.feedback_submitted.add(msg_id)
                            st.toast("Thank you for your feedback!", icon="✅")
                            st.rerun()
            elif msg_id and msg_id in st.session_state.feedback_submitted:
                st.caption("✅ Feedback submitted")


# ── Chat Input ────────────────────────────────────────────────────────────────

user_input = st.chat_input("Ask a question about your documents…")

if user_input:
    user_input = user_input.strip()
    if not user_input:
        st.stop()

    # Append user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Build conversation history for context (last 10 turns)
    conv_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-10:]
        if m["role"] in ("user", "assistant") and "content" in m
    ]

    # Call backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                with httpx.Client(timeout=HTTP_TIMEOUT) as client:
                    resp = client.post(
                        f"{BACKEND_URL}/api/chat/query",
                        json={
                            "query": user_input,
                            "session_id": st.session_state.session_id,
                            "conversation_history": conv_history,
                            "knowledge_domain": st.session_state.knowledge_domain,
                        },
                    )
                    data = resp.json()

            except httpx.ConnectError:
                data = {
                    "error": True,
                    "user_visible": True,
                    "ui_treatment": "inline",
                    "user_message": (
                        f"Cannot connect to the backend at {BACKEND_URL}. "
                        "Please ensure the server is running."
                    ),
                }
            except Exception as exc:
                data = {
                    "error": True,
                    "user_visible": True,
                    "ui_treatment": "inline",
                    "user_message": f"Request failed: {exc}",
                }

        # ── Handle response or error ───────────────────────────────────────────

        if data.get("error"):
            treatment = data.get("ui_treatment", "inline")
            message = data.get("user_message", "An error occurred.")

            if treatment == "inline":
                answer_text = f"⚠️ {message}"
                st.markdown(answer_text)
            elif treatment == "banner":
                st.warning(message)
                answer_text = f"⚠️ {message}"
            elif treatment == "modal":
                st.session_state.modal_errors.append(message)
                answer_text = f"⚠️ {message}"
                st.markdown(answer_text)
            else:  # toast
                st.toast(f"⚠️ {message}", icon="⚠️")
                answer_text = f"⚠️ {message}"
                st.markdown(answer_text)

            msg_id = str(uuid.uuid4())
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text,
                "msg_id": msg_id,
                "sources": [],
                "confidence": "low",
                "needs_clarification": False,
                "clarification_question": "",
                "rewritten_query": user_input,
                "original_query": user_input,
            })

        else:
            answer = data.get("answer", "")
            sources = data.get("sources", [])
            confidence = data.get("confidence", "medium")
            needs_clarification = data.get("needs_clarification", False)
            clarification_question = data.get("clarification_question", "")
            rewritten_query = data.get("rewritten_query", user_input)
            original_query = data.get("original_query", user_input)

            # Option B: domain restriction notice when no sources found
            user_info = _USERS.get(st.session_state.username, {})
            domain_label = user_info.get("label", st.session_state.knowledge_domain)
            if not sources and st.session_state.knowledge_domain:
                st.warning(
                    f"This question appears to be outside the **{domain_label}** knowledge domain. "
                    "No relevant documents were found for your query. "
                    "Please ask questions related to your domain or contact your administrator."
                )

            # Display answer
            st.markdown(answer)

            # Sources
            if sources:
                with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
                    for src in sources:
                        idx = src.get("index", "?")
                        source_file = Path(src.get("source_file", "unknown")).name
                        page = src.get("page_number")
                        section = src.get("section")
                        score = src.get("rerank_score", 0.0)

                        location_parts = [f"`{source_file}`"]
                        if page:
                            location_parts.append(f"page {page}")
                        if section:
                            location_parts.append(f"§ {section}")
                        location = " · ".join(location_parts)

                        st.markdown(f"**[{idx}]** {location} *(score: {score:.3f})*")
                        st.markdown(
                            f"> {src.get('text', '')[:300]}"
                            f"{'...' if len(src.get('text','')) > 300 else ''}"
                        )
                        st.divider()

            # Confidence
            badge_color = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(confidence, "🟡")
            st.caption(f"{badge_color} Confidence: {confidence}")

            # Rewrite notice
            if rewritten_query and original_query and rewritten_query != original_query:
                st.caption(f"🔄 Query was refined to: *{rewritten_query}*")

            # Clarification
            if needs_clarification and clarification_question:
                st.info(f"❓ **Clarification needed:** {clarification_question}")

            # Save for feedback
            msg_id = str(uuid.uuid4())
            st.session_state.pending_feedback[msg_id] = {
                "query": user_input,
                "rewritten_query": rewritten_query if rewritten_query != user_input else None,
                "answer": answer,
                "sources": sources,
            }

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "msg_id": msg_id,
                "sources": sources,
                "confidence": confidence,
                "needs_clarification": needs_clarification,
                "clarification_question": clarification_question,
                "rewritten_query": rewritten_query,
                "original_query": original_query,
            })

            # Inline feedback (shown immediately after new response)
            with st.expander("Rate this response", expanded=True):
                star_options = ["⭐", "⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"]
                rating_choice = st.radio(
                    "Your rating:",
                    options=star_options,
                    index=2,
                    horizontal=True,
                    key=f"rating_new_{msg_id}",
                    label_visibility="visible",
                )
                comment_text = st.text_area(
                    "Comment (optional):",
                    key=f"comment_new_{msg_id}",
                    height=68,
                    placeholder="What was helpful or unhelpful about this response?",
                )
                if st.button("Submit Feedback", key=f"fb_new_{msg_id}"):
                    rating_value = star_options.index(rating_choice) + 1
                    health_data = st.session_state.health_data or {}
                    llm_provider = health_data.get("llm", {}).get("provider", "unknown")

                    payload = {
                        "session_id": st.session_state.session_id,
                        "query": user_input,
                        "rewritten_query": rewritten_query if rewritten_query != user_input else None,
                        "answer": answer,
                        "retrieved_chunk_ids": [
                            str(s.get("id", s.get("index", ""))) for s in sources
                        ],
                        "rating": rating_value,
                        "comment": comment_text if comment_text.strip() else None,
                        "llm_provider": llm_provider,
                    }

                    result = _api_post("/api/feedback/submit", json=payload)
                    if result:
                        st.session_state.feedback_submitted.add(msg_id)
                        st.toast("Thank you for your feedback!", icon="✅")
                        st.rerun()
