import json
import os
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st


CONVERSATION_DIR = Path("conversation_history")


st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="RAG",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
    :root {
        --bg: #f3f6fb;
        --panel: rgba(255, 255, 255, 0.88);
        --panel-strong: #ffffff;
        --text: #10233f;
        --muted: #667085;
        --line: rgba(16, 35, 63, 0.10);
        --brand: #0f766e;
        --brand-2: #2563eb;
        --accent: #f59e0b;
        --danger: #dc2626;
        --success: #16a34a;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.10), transparent 26%),
            radial-gradient(circle at top right, rgba(15, 118, 110, 0.10), transparent 22%),
            linear-gradient(180deg, #f8fbff 0%, #eef3f9 100%);
        color: var(--text);
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 1.25rem;
        max-width: 100%;
    }

    .app-title {
        font-size: 2rem;
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -0.04em;
        color: var(--text);
        margin: 0;
    }

    .app-subtitle {
        color: var(--muted);
        font-size: 0.95rem;
        margin-top: 0.35rem;
    }

    .summary-strip {
        background: transparent;
        border: 0;
        border-radius: 0;
        padding: 0.15rem 0 0.45rem 0;
        margin: 0.4rem 0 0.8rem 0;
        box-shadow: none;
    }

    .summary-grid {
        display: grid;
        grid-template-columns: 2.2fr 1fr 1fr 1fr;
        gap: 10px;
    }

    .summary-card,
    .mini-card {
        background: rgba(255, 255, 255, 0.24);
        border: 1px solid rgba(16, 35, 63, 0.08);
        border-radius: 18px;
        padding: 0.8rem 0.9rem;
        box-shadow: none;
    }

    .summary-label,
    .mini-label,
    .section-kicker {
        color: var(--muted);
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.25rem;
    }

    .summary-value,
    .mini-value {
        color: var(--text);
        font-size: 1rem;
        font-weight: 700;
        line-height: 1.25;
    }

    .summary-note {
        color: var(--muted);
        font-size: 0.86rem;
        margin-top: 0.2rem;
    }

    .panel-shell {
        background: transparent;
        border: 0;
        border-radius: 0;
        box-shadow: none;
        padding: 0;
        backdrop-filter: none;
    }

    .panel-shell.open {
        min-height: 0;
    }

    .conversation-shell {
        min-height: 0;
        display: flex;
        flex-direction: column;
    }

    .conversation-body {
        flex: 1 1 auto;
    }

    .rail-shell {
        background: transparent;
        border: 0;
        box-shadow: none;
        padding: 0;
    }

    .rail-toggle {
        display: flex;
        justify-content: flex-start;
        margin-bottom: 0.5rem;
    }

    .rail-toggle.right {
        justify-content: flex-end;
    }

    .rail-toggle button {
        min-width: 40px !important;
        width: 40px !important;
        height: 40px !important;
        padding: 0 !important;
        border-radius: 14px !important;
        border: 1px solid rgba(16, 35, 63, 0.12) !important;
        background: rgba(255,255,255,0.78) !important;
    }

    .edge-hint {
        color: var(--muted);
        font-size: 0.72rem;
        writing-mode: vertical-rl;
        transform: rotate(180deg);
        letter-spacing: 0.08em;
        margin: 0 auto;
        padding: 0.6rem 0;
    }

    .panel-header {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.6rem;
    }

    .panel-title {
        font-size: 1rem;
        font-weight: 800;
        color: var(--text);
        margin: 0;
    }

    .panel-subtitle {
        color: var(--muted);
        font-size: 0.88rem;
        margin-top: 0.15rem;
    }

    .chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(15, 118, 110, 0.10);
        color: var(--brand);
        border: 1px solid rgba(15, 118, 110, 0.18);
        border-radius: 999px;
        padding: 0.22rem 0.68rem;
        font-size: 0.78rem;
        margin: 0.15rem 0.2rem 0.15rem 0;
    }

    .source-chip {
        display: inline-block;
        background: rgba(37, 99, 235, 0.12);
        color: var(--brand-2);
        border: 1px solid rgba(37, 99, 235, 0.18);
        border-radius: 999px;
        padding: 0.22rem 0.65rem;
        font-size: 0.78rem;
        margin-top: 0.35rem;
    }

    .session-list,
    .pdf-list {
        display: flex;
        flex-direction: column;
        gap: 0.55rem;
    }

    .session-item,
    .pdf-item {
        background: rgba(255, 255, 255, 0.20);
        border: 1px solid rgba(16, 35, 63, 0.08);
        border-radius: 16px;
        padding: 0.7rem 0.8rem;
        box-shadow: none;
    }

    .session-item.active,
    .pdf-item.active {
        border-color: rgba(37, 99, 235, 0.32);
        box-shadow: 0 0 0 1px rgba(37, 99, 235, 0.10);
    }

    .item-title {
        font-weight: 700;
        color: var(--text);
        font-size: 0.92rem;
        line-height: 1.25;
    }

    .item-meta {
        color: var(--muted);
        font-size: 0.82rem;
        margin-top: 0.18rem;
    }

    .item-preview {
        color: var(--text);
        font-size: 0.84rem;
        margin-top: 0.25rem;
        opacity: 0.88;
    }

    .quick-actions {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.6rem 0 0.2rem 0;
    }

    .quick-chip {
        border: 1px solid rgba(16, 35, 63, 0.10);
        background: rgba(255, 255, 255, 0.26);
        border-radius: 999px;
        padding: 0.42rem 0.72rem;
        font-size: 0.82rem;
        color: var(--text);
        cursor: pointer;
    }

    .stButton button {
        border-radius: 14px !important;
        font-weight: 600 !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }

    .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(15, 23, 42, 0.12);
    }

    .stChatMessage {
        border-radius: 18px;
    }

    @media (max-width: 1100px) {
        .summary-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 900px) {
        .panel-shell {
            min-height: auto;
        }

        .conversation-shell {
            min-height: auto;
        }

        .summary-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_agent():
    from backend.agent import get_agent as _get_agent

    return _get_agent()


def ensure_agent():
    if "agent" not in st.session_state:
        st.session_state.agent = get_agent()
    if "rag" not in st.session_state:
        st.session_state.rag = st.session_state.agent.rag
    return st.session_state.agent


def truncate(text: str, limit: int = 72) -> str:
    text = (text or "").replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def format_bytes(size_bytes: int) -> str:
    if size_bytes is None:
        return "0 B"
    size = float(size_bytes)
    units = ["B", "KB", "MB", "GB"]
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} B"


def list_saved_sessions():
    sessions = []
    if not CONVERSATION_DIR.exists():
        return sessions

    for file_path in sorted(CONVERSATION_DIR.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        session_id = file_path.stem
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                raw_messages = json.load(handle)
        except Exception:
            raw_messages = []

        user_messages = [msg.get("content", "") for msg in raw_messages if msg.get("type") == "human"]
        turns = len(user_messages)
        preview = truncate(user_messages[-1] if user_messages else "Empty conversation", 54)

        sessions.append(
            {
                "session_id": session_id,
                "turns": turns,
                "preview": preview,
                "updated_at": datetime.fromtimestamp(file_path.stat().st_mtime).strftime("%b %d, %H:%M"),
            }
        )

    return sessions


def sync_document_state_from_rag():
    rag = st.session_state.rag
    st.session_state.document_name = rag.current_pdf_name
    st.session_state.processed = rag.current_pdf_id is not None
    st.session_state.chunks_count = len(rag.active_chunks)
    st.session_state.pages_count = len({chunk.get("page_number") for chunk in rag.active_chunks}) if rag.active_chunks else 0
    st.session_state.text_length = sum(len(chunk.get("content", "")) for chunk in rag.active_chunks) if rag.active_chunks else 0
    st.session_state.processing_time = None
    st.session_state.selected_pdf_id = rag.current_pdf_id


def reset_chat_view():
    st.session_state.chat_history = []
    st.session_state.latest_report = None


def clear_current_session():
    agent = ensure_agent()
    agent.clear_session(st.session_state.session_id)
    reset_chat_view()


def switch_to_new_session():
    agent = ensure_agent()
    agent.clear_session(st.session_state.session_id)
    st.session_state.session_id = str(uuid.uuid4())[:8]
    reset_chat_view()
    st.session_state.selected_history_session = st.session_state.session_id


def load_history_session(session_id: str):
    agent = ensure_agent()
    st.session_state.session_id = session_id
    st.session_state.chat_history = agent.get_chat_history(session_id)
    st.session_state.latest_report = None
    st.session_state.selected_history_session = session_id


def load_selected_pdf(pdf_id: int):
    agent = ensure_agent()
    with st.spinner("Loading PDF from the library..."):
        if agent.rag.load_pdf_from_db(pdf_id):
            clear_current_session()
            sync_document_state_from_rag()
            st.session_state.chat_history = []
            st.session_state.selected_pdf_id = pdf_id
            st.session_state.selected_history_session = st.session_state.session_id
            st.success("PDF loaded successfully.")
            st.rerun()
        else:
            st.error("Failed to load the selected PDF.")


def delete_selected_pdf(pdf_id: int, label: str):
    agent = ensure_agent()
    deleted = agent.rag.delete_pdf(pdf_id)
    if not deleted:
        st.error("Could not delete the selected PDF.")
        return

    if st.session_state.rag.current_pdf_id == pdf_id:
        st.session_state.rag.current_pdf_id = None
        st.session_state.rag.current_pdf_name = None
        st.session_state.rag.active_chunks = []
        st.session_state.rag.active_embeddings = None
        st.session_state.document_name = None
        st.session_state.processed = False
        st.session_state.chunks_count = None
        st.session_state.pages_count = None
        st.session_state.text_length = None
        st.session_state.processing_time = None
        reset_chat_view()
        agent.clear_session(st.session_state.session_id)

    st.session_state.selected_pdf_id = None
    st.warning(f"Deleted {label}.")
    st.rerun()


def render_session_panel():
    if st.session_state.left_panel_minimized:
        st.markdown('<div class="rail-shell">', unsafe_allow_html=True)
        st.markdown('<div class="edge-hint">CONVERSATION</div>', unsafe_allow_html=True)
        if st.button(">", use_container_width=True, key="expand_left"):
            st.session_state.left_panel_minimized = False
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    st.markdown(
        """
        <div class="panel-shell open">
        """,
        unsafe_allow_html=True,
    )

    header_left, header_right = st.columns([0.82, 0.18])
    with header_left:
        st.markdown(
            """
            <div class="panel-header">
                <div>
                    <div class="panel-title">Conversation</div>
                    <div class="panel-subtitle">Chat history, session controls, and report generation</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with header_right:
        if st.button("<", use_container_width=True, key="min_left"):
            st.session_state.left_panel_minimized = True
            st.rerun()

    c_report, c_clear = st.columns([0.68, 0.32])
    with c_report:
        report_type = st.selectbox(
            "Report format",
            ["Standard", "Detailed", "Executive Summary"],
            index=0,
            key="report_format_left",
        )
    with c_clear:
        if st.button("New Chat", use_container_width=True, key="left_new_chat"):
            clear_current_session()
            st.rerun()

    report_disabled = not (st.session_state.processed and st.session_state.chat_history)
    if st.button("Generate Report", use_container_width=True, type="primary", disabled=report_disabled, key="generate_report_left"):
        agent = ensure_agent()
        format_map = {
            "Standard": "standard",
            "Detailed": "detailed",
            "Executive Summary": "executive",
        }
        with st.spinner("Creating report..."):
            report = agent.generate_report(
                chat_history=st.session_state.chat_history,
                document_name=(st.session_state.document_name or "Document").replace(".pdf", ""),
                session_id=st.session_state.session_id,
                report_format=format_map[report_type],
            )
            st.session_state.latest_report = report
            filename = (st.session_state.document_name or "document").replace(".pdf", "")
            agent.save_report(report, filename)
        st.success("Report is ready.")

    if st.session_state.latest_report:
        st.download_button(
            "Download Latest Report",
            data=st.session_state.latest_report,
            file_name=f"{(st.session_state.document_name or 'document').replace('.pdf', '')}_{datetime.now().strftime('%Y%m%d')}_report.txt",
            mime="text/plain",
            use_container_width=True,
            key="download_report_left",
        )

    st.markdown('<div class="section-kicker">Current session</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="mini-card">
            <div class="mini-label">Session ID</div>
            <div class="mini-value">{st.session_state.session_id}</div>
            <div class="summary-note">{len(st.session_state.chat_history)} messages in the open conversation</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sessions = list_saved_sessions()
    st.markdown('<div class="section-kicker" style="margin-top: 0.8rem;">Conversation history</div>', unsafe_allow_html=True)
    if sessions:
        session_map = {item["session_id"]: item for item in sessions}
        default_session = st.session_state.selected_history_session if st.session_state.selected_history_session in session_map else st.session_state.session_id
        if default_session not in session_map:
            default_session = sessions[0]["session_id"]

        selected_session = st.selectbox(
            "Recent chats",
            options=[item["session_id"] for item in sessions],
            index=[item["session_id"] for item in sessions].index(default_session),
            format_func=lambda sid: f"{truncate(session_map[sid]['preview'], 34)}  |  {session_map[sid]['turns']} turns  |  {session_map[sid]['updated_at']}",
            label_visibility="collapsed",
            key="history_selector",
        )
        st.session_state.selected_history_session = selected_session

        selected_meta = session_map[selected_session]
        st.markdown(
            f"""
            <div class="session-item{' active' if selected_session == st.session_state.session_id else ''}">
                <div class="item-title">{selected_session}</div>
                <div class="item-meta">{selected_meta['turns']} turns | Updated {selected_meta['updated_at']}</div>
                <div class="item-preview">{selected_meta['preview']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open conversation", use_container_width=True, key="open_history_session"):
            load_history_session(selected_session)
            st.rerun()
    else:
        st.info("No saved conversations yet. Start chatting to build history.")

    st.markdown(
        f"""
        <div class="mini-card" style="margin-top: 0.8rem;">
            <div class="mini-label">Chat actions</div>
            <div class="mini-value">New Session</div>
            <div class="summary-note">Starts a clean thread with a new session ID.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("New Session", use_container_width=True, key="new_session_left"):
        switch_to_new_session()
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


def render_center_panel():
    st.markdown(
        """
        <div class="app-title">AI Research Assistant</div>
        <div class="app-subtitle">ChatGPT-style research workspace for PDF conversations, retrieval, and reports.</div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.processed:
        current_name = st.session_state.document_name or "Unnamed PDF"
        summary_html = f"""
        <div class="summary-strip">
            <div class="summary-grid">
                <div class="summary-card">
                    <div class="summary-label">Selected PDF</div>
                    <div class="summary-value">{current_name}</div>
                    <div class="summary-note">Active document for this conversation</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">Pages</div>
                    <div class="summary-value">{st.session_state.pages_count or 0}</div>
                    <div class="summary-note">Readable pages indexed</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">Chunks</div>
                    <div class="summary-value">{st.session_state.chunks_count or 0}</div>
                    <div class="summary-note">Searchable segments in SQLite</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">Text size</div>
                    <div class="summary-value">{(st.session_state.text_length or 0):,}</div>
                    <div class="summary-note">Characters processed</div>
                </div>
            </div>
        </div>
        """
        st.markdown(summary_html, unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div class="summary-strip">
                <div class="summary-grid">
                    <div class="summary-card">
                        <div class="summary-label">No PDF loaded</div>
                        <div class="summary-value">Search the library on the right</div>
                        <div class="summary-note">Load a document to start a new chat thread</div>
                    </div>
                    <div class="summary-card">
                        <div class="summary-label">Tip</div>
                        <div class="summary-value">Use quick prompts</div>
                        <div class="summary-note">Summaries, risks, action items, comparisons</div>
                    </div>
                    <div class="summary-card">
                        <div class="summary-label">Session</div>
                        <div class="summary-value">Ready</div>
                        <div class="summary-note">Conversation memory is available</div>
                    </div>
                    <div class="summary-card">
                        <div class="summary-label">Report</div>
                        <div class="summary-value">Disabled</div>
                        <div class="summary-note">Enable after chatting with a PDF</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="panel-shell open conversation-shell">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel-header">
            <div>
                <div class="panel-title">Conversation</div>
                <div class="panel-subtitle">Main chat surface with document-grounded answers and sources</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.processed:
        st.info("Load a PDF from the right panel to start chatting.")
    else:
        st.markdown('<div class="conversation-body">', unsafe_allow_html=True)
        if not st.session_state.chat_history:
            st.markdown(
                """
                <div class="quick-actions">
                    <span class="quick-chip">Summarize the document</span>
                    <span class="quick-chip">Find key risks</span>
                    <span class="quick-chip">List action items</span>
                    <span class="quick-chip">Compare sections</span>
                    <span class="quick-chip">Explain this topic</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("sources"):
                    source_label = ", ".join(f"Page {src}" for src in message["sources"])
                    st.markdown(f'<span class="source-chip">Sources: {source_label}</span>', unsafe_allow_html=True)

        question = st.chat_input("Ask a question about the selected PDF...")
        if question:
            agent = ensure_agent()
            st.session_state.chat_history.append({"role": "user", "content": question})

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing document context..."):
                    try:
                        result = agent.ask(question, st.session_state.session_id)
                        answer = result["answer"]
                        sources = result["sources"]
                    except Exception as exc:
                        answer, sources = f"Sorry, an error occurred: {exc}", []

                st.markdown(answer)
                if sources:
                    source_label = ", ".join(f"Page {src}" for src in sources)
                    st.markdown(f'<span class="source-chip">Sources: {source_label}</span>', unsafe_allow_html=True)

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )
            st.rerun()

        if st.session_state.chat_history:
            st.divider()
            user_msgs = sum(1 for msg in st.session_state.chat_history if msg["role"] == "user")
            ai_msgs = sum(1 for msg in st.session_state.chat_history if msg["role"] == "assistant")
            c1, c2, c3 = st.columns(3)
            c1.metric("User messages", user_msgs)
            c2.metric("Assistant replies", ai_msgs)
            c3.metric("Turns", min(user_msgs, ai_msgs))
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_pdf_panel():
    if st.session_state.right_panel_minimized:
        st.markdown('<div class="rail-shell">', unsafe_allow_html=True)
        st.markdown('<div class="edge-hint">PDF LIBRARY</div>', unsafe_allow_html=True)
        if st.button("<", use_container_width=True, key="expand_right"):
            st.session_state.right_panel_minimized = False
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    st.markdown("<div class='panel-shell open'>", unsafe_allow_html=True)
    header_left, header_right = st.columns([0.82, 0.18])
    with header_left:
        st.markdown(
            """
            <div class="panel-header">
                <div>
                    <div class="panel-title">PDF Library</div>
                    <div class="panel-subtitle">Search, load, and delete any indexed PDF</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with header_right:
        if st.button(">", use_container_width=True, key="min_right"):
            st.session_state.right_panel_minimized = True
            st.rerun()

    st.text_input("Search PDFs", placeholder="Search by file name...", key="pdf_search_query")
    search_query = st.session_state.pdf_search_query.strip().lower()

    pdfs = st.session_state.db.get_all_pdfs()
    if search_query:
        pdfs = [pdf for pdf in pdfs if search_query in pdf["pdf_name"].lower()]

    if pdfs:
        pdf_label_map = {
            pdf["pdf_id"]: f"{pdf['pdf_name']}  |  {pdf['chunk_count']} chunks  |  {format_bytes(pdf['file_size'])}"
            for pdf in pdfs
        }
        default_pdf_id = st.session_state.selected_pdf_id if st.session_state.selected_pdf_id in pdf_label_map else pdfs[0]["pdf_id"]
        selected_pdf_id = st.selectbox(
            "Indexed PDFs",
            options=[pdf["pdf_id"] for pdf in pdfs],
            index=[pdf["pdf_id"] for pdf in pdfs].index(default_pdf_id),
            format_func=lambda pid: pdf_label_map[pid],
            label_visibility="collapsed",
            key="library_pdf_picker",
        )
        st.session_state.selected_pdf_id = selected_pdf_id
        selected_pdf = next(pdf for pdf in pdfs if pdf["pdf_id"] == selected_pdf_id)

        st.markdown(
            f"""
            <div class="pdf-item{' active' if st.session_state.processed and st.session_state.rag.current_pdf_id == selected_pdf_id else ''}">
                <div class="item-title">{selected_pdf['pdf_name']}</div>
                <div class="item-meta">PDF ID {selected_pdf['pdf_id']} | {selected_pdf['chunk_count']} chunks | {format_bytes(selected_pdf['file_size'])}</div>
                <div class="item-preview">Updated {selected_pdf['updated_at']} | Created {selected_pdf['created_at']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        load_col, delete_col = st.columns(2)
        with load_col:
            if st.button("Load selected", use_container_width=True, type="primary", key="load_pdf_btn"):
                load_selected_pdf(selected_pdf_id)
        with delete_col:
            if st.button("Delete selected", use_container_width=True, key="delete_pdf_btn"):
                delete_selected_pdf(selected_pdf_id, selected_pdf["pdf_name"])
    else:
        if search_query:
            st.warning("No PDFs match the search query.")
        else:
            st.info("No PDFs saved yet.")

    st.divider()
    st.markdown('<div class="section-kicker">Upload new PDF</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], key="db_upload")

    if uploaded_file:
        st.caption(f"Selected: {uploaded_file.name}")
        file_size_mb = uploaded_file.size / (1024 * 1024) if getattr(uploaded_file, "size", None) else 0
        st.caption(f"Size: {file_size_mb:.2f} MB")

        if st.button("Process and Index PDF", use_container_width=True, type="primary", key="sidebar_process"):
            agent = ensure_agent()
            tmp_path = None
            progress_box = st.empty()
            progress_bar = st.progress(0, text="Starting indexing...")
            eta_box = st.empty()
            start_time = time.time()

            def progress_callback(percent, message):
                progress_bar.progress(percent, text=f"{percent}% - {message}")
                elapsed = time.time() - start_time
                remaining = 0
                if percent > 0:
                    remaining = max(0, (elapsed * (100 - percent)) / max(percent, 1))
                progress_box.info(message)
                eta_box.caption(f"Progress: {percent}% complete | Estimated remaining: {remaining:.1f} sec")

            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    tmp_path = tmp_file.name

                result = agent.rag.index_pdf(
                    tmp_path,
                    pdf_name=uploaded_file.name,
                    progress_callback=progress_callback,
                )

                agent.clear_session(st.session_state.session_id)
                st.session_state.document_name = result.get("pdf_name", uploaded_file.name)
                st.session_state.processed = True
                st.session_state.processing_time = result.get("time", 0)
                st.session_state.chunks_count = result.get("chunks", 0)
                st.session_state.pages_count = result.get("pages", 0)
                st.session_state.text_length = result.get("text_length", 0)
                st.session_state.chat_history = []
                st.session_state.latest_report = None
                st.session_state.selected_pdf_id = result.get("pdf_id")
                st.session_state.selected_history_session = st.session_state.session_id
                st.session_state.rag.current_pdf_id = result.get("pdf_id")
                st.session_state.rag.current_pdf_name = result.get("pdf_name", uploaded_file.name)

                if result.get("status") == "cached":
                    st.success("Loaded instantly from library.")
                else:
                    st.success("Document indexed and saved to library.")

                progress_bar.progress(100, text="100% - Indexing complete")
                progress_box.success("Done")
                eta_box.caption("Ready")
                st.rerun()
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    st.markdown("</div>", unsafe_allow_html=True)


if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "document_name" not in st.session_state:
    st.session_state.document_name = None
if "processed" not in st.session_state:
    st.session_state.processed = False
if "processing_time" not in st.session_state:
    st.session_state.processing_time = None
if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = None
if "pages_count" not in st.session_state:
    st.session_state.pages_count = None
if "text_length" not in st.session_state:
    st.session_state.text_length = None
if "latest_report" not in st.session_state:
    st.session_state.latest_report = None
if "selected_pdf_id" not in st.session_state:
    st.session_state.selected_pdf_id = None
if "selected_history_session" not in st.session_state:
    st.session_state.selected_history_session = st.session_state.session_id
if "left_panel_minimized" not in st.session_state:
    st.session_state.left_panel_minimized = False
if "right_panel_minimized" not in st.session_state:
    st.session_state.right_panel_minimized = False
if "pdf_search_query" not in st.session_state:
    st.session_state.pdf_search_query = ""
if "db" not in st.session_state:
    from backend.database import PDFDatabase

    st.session_state.db = PDFDatabase()

ensure_agent()
sync_document_state_from_rag()


left_weight = 0.11 if st.session_state.left_panel_minimized else 0.95
right_weight = 0.11 if st.session_state.right_panel_minimized else 1.18
center_weight = 4.0 if st.session_state.left_panel_minimized and st.session_state.right_panel_minimized else 3.1
if not st.session_state.left_panel_minimized and not st.session_state.right_panel_minimized:
    center_weight = 2.35
elif st.session_state.left_panel_minimized or st.session_state.right_panel_minimized:
    center_weight = 3.25

top_left, top_center, top_right = st.columns([left_weight, center_weight, right_weight], gap="small")

with top_left:
    render_session_panel()

with top_center:
    render_center_panel()

with top_right:
    render_pdf_panel()


st.caption("Local PDF RAG workspace with searchable library, persistent conversation history, and one-click report generation.")
