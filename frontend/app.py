
# ============================================================
# 1. IMPORTS AND PROJECT PATH
# ============================================================

import sys
import re
import hashlib
import subprocess
from pathlib import Path

import streamlit as st

# Find the root RAG project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Make the project root available for Python imports
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Connect the existing RAG backend
from src.rag_pipeline import answer_question


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "navigation" not in st.session_state:
    st.session_state.navigation = "Dashboard"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ============================================================
# 4. PATHS
# ============================================================

RAW_DIR = PROJECT_ROOT / "data" / "raw"


# ============================================================
# 5. NAVIGATION FUNCTIONS
# ============================================================

def navigate_to(page):
    """
    Change navigation through a button callback.

    This callback runs before Streamlit recreates
    the sidebar radio widget.
    """
    st.session_state.navigation = page


def clear_chat():
    """Clear the current conversation."""
    st.session_state.chat_history = []


# ============================================================
# 6. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* Main page */

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.2);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

/* Headings */

.page-title {
    font-size: 34px;
    font-weight: 750;
    letter-spacing: -1px;
    margin-bottom: 4px;
}

.page-description {
    color: gray;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

/* Buttons */

.stButton > button {
    border-radius: 10px;
    min-height: 42px;
    font-weight: 600;
}

/* Chat */

[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 12px;
}

/* Input */

[data-testid="stChatInput"] {
    border-radius: 12px;
}

/* Dividers */

hr {
    opacity: 0.25;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 7. REUSABLE UI FUNCTIONS
# ============================================================

def page_heading(title, description):
    """Display a consistent page heading."""

    st.markdown(
        f'<div class="page-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="page-description">{description}</div>',
        unsafe_allow_html=True
    )


def display_sources(sources):
    """Display source filenames and page numbers."""

    if not sources:
        return

    with st.expander("📚 View Sources"):

        for source in sources:

            filename = source.get("filename", "Unknown")
            page = source.get("page_number", "Unknown")

            st.markdown(
                f"📄 **{filename}** · Page {page}"
            )


def get_pdf_files():
    """Return PDFs currently saved in data/raw."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    return sorted(
        RAW_DIR.glob("*.pdf"),
        key=lambda file: file.name.lower()
    )


def save_uploaded_pdfs(uploaded_files):
    """
    Save uploaded PDFs using a content-based filename.

    This prevents files with different contents from
    accidentally overwriting one another.
    """

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    saved_files = []

    for uploaded_file in uploaded_files:

        content = uploaded_file.getvalue()

        if not content.startswith(b"%PDF-"):
            raise ValueError(
                f"{uploaded_file.name} does not appear to be a valid PDF."
            )

        original_stem = Path(uploaded_file.name).stem

        safe_stem = re.sub(
            r'[<>:"/\\|?*]+',
            "_",
            original_stem
        ).strip(" .")

        if not safe_stem:
            safe_stem = "document"

        content_hash = hashlib.sha256(content).hexdigest()[:12]

        filename = f"{safe_stem}_{content_hash}.pdf"

        destination = RAW_DIR / filename

        destination.write_bytes(content)

        saved_files.append(destination)

    return saved_files


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🧠 RAG Assistant")

    st.caption("Your intelligent document companion")

    st.divider()

    st.markdown("#### WORKSPACE")

    # The radio owns the navigation session-state key.
    # Dashboard buttons change it only through callbacks.

    st.radio(
        "Navigation",
        options=[
            "Dashboard",
            "Chat",
            "Documents",
            "Upload PDFs"
        ],
        key="navigation",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("#### TECHNOLOGY")

    st.caption("🐍 Python")
    st.caption("⚡ Streamlit")
    st.caption("🗄️ ChromaDB")
    st.caption("🤖 Gemini")

    st.divider()

    st.caption("Retrieval-Augmented Generation")


# ============================================================
# 9. DASHBOARD
# ============================================================

if st.session_state.navigation == "Dashboard":

    page_heading(
        "Dashboard",
        "Manage your documents and interact with your knowledge base."
    )

    pdf_files = get_pdf_files()

    st.subheader("System Overview")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:

        with st.container(border=True, height=190):

            st.markdown("### 📄 Documents")

            st.metric(
                "PDF files",
                len(pdf_files)
            )

            st.caption("Files saved in data/raw/")

    with col2:

        with st.container(border=True, height=190):

            st.markdown("### 🗂️ Knowledge Base")

            st.metric(
                "Indexed chunks",
                "—"
            )

            st.caption("Live ChromaDB statistics not connected yet.")

    with col3:

        with st.container(border=True, height=190):

            st.markdown("### 🤖 RAG Pipeline")

            st.metric(
                "Integration",
                "Ready"
            )

            st.caption("Connected to the existing RAG pipeline.")

    st.divider()

    st.subheader("Welcome to your RAG Assistant")

    st.write(
        "Your document intelligence workspace. "
        "Upload PDF files, build a searchable knowledge base, "
        "and ask questions using natural language."
    )

    st.divider()

    st.subheader("Quick Access")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:

        with st.container(border=True, height=230):

            st.markdown("### 💬 Chat")

            st.write(
                "Ask questions and get answers "
                "grounded in your documents."
            )

            st.write("")

            st.button(
                "Open Chat →",
                key="go_chat",
                use_container_width=True,
                on_click=navigate_to,
                args=("Chat",)
            )

    with col2:

        with st.container(border=True, height=230):

            st.markdown("### 📚 Documents")

            st.write(
                "View the PDF files saved "
                "in your document collection."
            )

            st.write("")

            st.button(
                "View Documents →",
                key="go_documents",
                use_container_width=True,
                on_click=navigate_to,
                args=("Documents",)
            )

    with col3:

        with st.container(border=True, height=230):

            st.markdown("### 📤 Upload PDFs")

            st.write(
                "Add PDF documents and process "
                "them into your knowledge base."
            )

            st.write("")

            st.button(
                "Upload Documents →",
                key="go_upload",
                use_container_width=True,
                on_click=navigate_to,
                args=("Upload PDFs",)
            )


# ============================================================
# 10. CHAT PAGE
# ============================================================

elif st.session_state.navigation == "Chat":

    page_heading(
        "Chat with Your Documents",
        "Ask questions and retrieve answers from your knowledge base."
    )

    # Chat toolbar

    col1, col2 = st.columns([5, 1])

    with col2:

        st.button(
            "🗑️ Clear Chat",
            use_container_width=True,
            on_click=clear_chat
        )

    st.divider()

    # Initial assistant message

    if not st.session_state.chat_history:

        with st.chat_message("assistant"):

            st.markdown(
                "Hello! 👋\n\n"
                "I am your RAG Assistant. Ask me anything "
                "about your indexed PDF documents."
            )

    # Display conversation history

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            display_sources(
                message.get("sources", [])
            )

    # Question input

    prompt = st.chat_input(
        "Ask a question about your documents..."
    )

    if prompt:

        # Save user message

        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt
        })

        # Generate grounded response

        try:

            with st.spinner(
                "🔍 Searching documents and generating answer..."
            ):

                result = answer_question(prompt)

            if isinstance(result, dict):

                answer = result.get(
                    "answer",
                    "No answer was returned."
                )

                sources = result.get(
                    "sources",
                    []
                )

            else:

                answer = str(result)
                sources = []

            # Store assistant response

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as error:

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": (
                    "Sorry, an error occurred while processing "
                    "your question. Please check the application "
                    "terminal for details."
                ),
                "sources": []
            })

            st.error(f"RAG processing error: {error}")

        st.rerun()


# ============================================================
# 11. DOCUMENT LIBRARY
# ============================================================

elif st.session_state.navigation == "Documents":

    page_heading(
        "Document Library",
        "View PDF documents saved in your RAG project."
    )

    pdf_files = get_pdf_files()

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.metric(
                "Total PDF files",
                len(pdf_files)
            )

    with col2:

        with st.container(border=True):

            total_size = sum(
                file.stat().st_size for file in pdf_files
            )

            st.metric(
                "Storage used",
                f"{total_size / (1024 * 1024):.2f} MB"
            )

    st.divider()

    st.subheader("Your Documents")

    if not pdf_files:

        st.info(
            "No PDF files found. Upload documents to get started."
        )

        if st.button("Upload your first PDF →"):

            st.session_state.navigation = "Upload PDFs"
            st.rerun()

    else:

        for index, pdf_file in enumerate(pdf_files, start=1):

            with st.container(border=True):

                col1, col2 = st.columns([4, 1])

                with col1:

                    st.markdown(f"**📄 {pdf_file.name}**")

                    size_mb = (
                        pdf_file.stat().st_size / (1024 * 1024)
                    )

                    st.caption(
                        f"File size: {size_mb:.2f} MB"
                    )

                with col2:

                    st.caption("Saved")


# ============================================================
# 12. PDF UPLOAD AND INGESTION
# ============================================================

elif st.session_state.navigation == "Upload PDFs":

    page_heading(
        "Upload PDF Documents",
        "Add documents to your RAG knowledge base."
    )

    st.subheader("Select Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader"
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} PDF file(s) selected."
        )

        for uploaded_file in uploaded_files:

            st.write(
                f"📄 {uploaded_file.name}"
            )

    st.divider()

    st.subheader("Process Documents")

    st.write(
        "Save the selected PDFs and run your existing "
        "folder-based ingestion pipeline."
    )

    if st.button(
        "🚀 Save and Process PDFs",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files
    ):

        try:

            # Save uploaded documents

            saved_files = save_uploaded_pdfs(uploaded_files)

            st.success(
                f"{len(saved_files)} PDF file(s) saved successfully."
            )

            # Run existing ingestion module

            with st.spinner(
                "Processing documents: extracting text, "
                "creating chunks, generating embeddings "
                "and updating ChromaDB..."
            ):

                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.ingestion"
                    ],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=900
                )

            if result.returncode == 0:

                st.success(
                    "Document ingestion completed successfully!"
                )

                if result.stdout:

                    with st.expander("View processing log"):

                        st.code(
                            result.stdout,
                            language="text"
                        )

            else:

                st.error(
                    "The ingestion process failed."
                )

                if result.stdout:

                    st.text("Standard output:")
                    st.code(result.stdout)

                if result.stderr:

                    st.text("Error details:")
                    st.code(result.stderr)

        except subprocess.TimeoutExpired:

            st.error(
                "Document processing exceeded the 15-minute limit."
            )

        except Exception as error:

            st.error(
                f"Upload or processing error: {error}"
            )


# ============================================================
# END OF RAG ASSISTANT
# ============================================================
