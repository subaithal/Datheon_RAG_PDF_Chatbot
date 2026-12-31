
import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import hashlib
import base64
from io import BytesIO

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Datheon AI | PDF Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- PREMIUM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f7f8fc;
}

header {
    visibility: hidden;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 1rem;
    max-width: 1600px;
}

[data-testid="stSidebar"] {
    background: #171522;
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

.brand {
    background: linear-gradient(135deg,#7046e8,#a17afc);
    padding: 22px;
    border-radius: 18px;
    color: white;
    margin-bottom: 20px;
}

.brand h2 {
    color: white;
    font-size: 25px;
    margin: 0;
}

.brand p {
    color: #eee7ff;
    font-size: 12px;
    margin-top: 7px;
}

.topbar {
    background: white;
    border: 1px solid #ececf3;
    border-radius: 16px;
    padding: 17px 22px;
    margin-bottom: 18px;
}

.topbar h2 {
    color: #242036;
    font-size: 23px;
    margin: 0;
}

.topbar p {
    color: #858398;
    font-size: 12px;
    margin: 5px 0 0 0;
}

.section-card {
    background: white;
    border: 1px solid #e9e8f1;
    border-radius: 17px;
    padding: 16px;
    min-height: 100px;
}

.section-title {
    font-size: 17px;
    font-weight: 700;
    color: #28243a;
    margin-bottom: 12px;
}

.pdf-frame {
    width: 100%;
    height: 690px;
    border: none;
    border-radius: 12px;
    background: #f0f0f5;
}

.stButton button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid #e7e2f4;
    transition: all .2s ease;
}

.stButton button:hover {
    border-color: #8055e8;
    color: #7046d5;
}

.stChatMessage {
    border-radius: 15px;
}

[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #eceaf3;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 12px;
}

.stChatInput {
    border-radius: 14px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 13px;
    border: 1px solid #eceaf3;
    border-radius: 13px;
}

.small-note {
    color: #858398;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_doc" not in st.session_state:
    st.session_state.active_doc = None

# ---------------- AI MODEL ----------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- PDF PROCESSING ----------------

@st.cache_resource(show_spinner="Reading PDF and building semantic search index...")
def build_index(pdf_bytes):

    reader = PdfReader(BytesIO(pdf_bytes))

    chunks = []
    chunk_sources = []

    for page_no, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""
        text = text.strip()

        size = 700
        overlap = 100

        for start in range(0, len(text), size - overlap):

            part = text[start:start + size].strip()

            if part:
                chunks.append(part)
                chunk_sources.append(page_no)

    if not chunks:
        return None

    model = load_model()

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return {
        "index": index,
        "chunks": chunks,
        "sources": chunk_sources,
        "pages": len(reader.pages)
    }


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <h2>📚 Datheon AI</h2>
        <p>Intelligent Document Assistant</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🧭 Navigation")

    st.markdown("💬  AI Document Chat")
    st.markdown("📄  PDF Documents")
    st.markdown("🔍  Semantic Search")

    st.divider()

    st.markdown("### 📤 Upload Document")

    uploaded_pdf = st.file_uploader(
        "Choose your PDF",
        type=["pdf"],
        help="Upload a PDF to start chatting."
    )

    st.divider()

    st.markdown("### ⚙️ Project Details")
    st.caption("Python + Streamlit")
    st.caption("Sentence Transformers")
    st.caption("FAISS Vector Search")
    st.caption("PyPDF")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Developed by Subaithal S")
    st.caption("© 2026 Datheon AI")


# ---------------- HEADER ----------------

st.markdown("""
<div class="topbar">
    <h2>✨ AI PDF Workspace</h2>
    <p>Read, explore and ask questions about your documents.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- DOCUMENT ----------------

if uploaded_pdf:

    pdf_bytes = uploaded_pdf.getvalue()

    doc_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Clear old chat when a different PDF is uploaded
    if st.session_state.active_doc != doc_hash:
        st.session_state.messages = []
        st.session_state.active_doc = doc_hash

    data = build_index(pdf_bytes)

    if data is None:
        st.error("No readable text found in this PDF.")
        st.stop()

    # Document information
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📄 PDF Pages", data["pages"])

    with col2:
        st.metric("🧩 Text Chunks", len(data["chunks"]))

    with col3:
        st.metric("🔎 Search Type", "Semantic")

    st.markdown("---")

    # ---------------- TWO PANEL LAYOUT ----------------

    pdf_col, chat_col = st.columns(
        [1.08, 0.92],
        gap="medium"
    )

    # ---------------- PDF VIEWER ----------------

    with pdf_col:

        st.markdown(
            '<div class="section-title">📄 Document Viewer</div>',
            unsafe_allow_html=True
        )

        st.caption(uploaded_pdf.name)

        encoded_pdf = base64.b64encode(
            pdf_bytes
        ).decode("utf-8")

        pdf_html = f"""
        <iframe
            class="pdf-frame"
            src="data:application/pdf;base64,{encoded_pdf}#toolbar=1&navpanes=0&view=FitH"
            type="application/pdf">
        </iframe>
        """

        components.html(
            pdf_html,
            height=710,
            scrolling=False
        )

        st.download_button(
            "⬇️ Download Original PDF",
            data=pdf_bytes,
            file_name=uploaded_pdf.name,
            mime="application/pdf",
            use_container_width=True
        )

    # ---------------- CHAT ASSISTANT ----------------

    with chat_col:

        st.markdown(
            '<div class="section-title">🤖 AI Document Assistant</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Ask questions about the uploaded document."
        )

        st.info(
            f"📚 Connected document: {uploaded_pdf.name}"
        )

        # Suggested questions
        st.markdown("**✨ Try asking**")

        suggestions = [
            "Summarize this document",
            "What are the main topics?",
            "Explain the introduction",
        ]

        suggestion_cols = st.columns(1)

        for suggestion in suggestions:

            if st.button(
                suggestion,
                key="suggest_" + suggestion,
                use_container_width=True
            ):
                st.session_state.pending_question = suggestion

        st.divider()

        # Display chat history
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        # Question input
        question = st.chat_input(
            "Ask anything about your PDF..."
        )

        if not question and "pending_question" in st.session_state:
            question = st.session_state.pending_question
            del st.session_state.pending_question

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Searching your document..."):

                    model = load_model()

                    q_vector = model.encode(
                        [question],
                        normalize_embeddings=True
                    ).astype("float32")

                    k = min(3, len(data["chunks"]))

                    scores, indices = data["index"].search(
                        q_vector,
                        k
                    )

                    answer_parts = []
                    source_pages = []

                    for score, idx in zip(
                        scores[0],
                        indices[0]
                    ):

                        if idx >= 0 and score > 0.15:

                            answer_parts.append(
                                data["chunks"][idx]
                            )

                            source_pages.append(
                                data["sources"][idx]
                            )

                    if answer_parts:

                        st.markdown("### ✨ Relevant Information")

                        response = (
                            "**Relevant information from your PDF:**\n\n"
                        )

                        for i, part in enumerate(
                            answer_parts,
                            start=1
                        ):

                            st.markdown(f"**Result {i}**")
                            st.markdown(part)
                            st.divider()

                            response += (
                                f"**Result {i}**\n\n"
                                + part
                                + "\n\n---\n\n"
                            )

                        pages = sorted(set(source_pages))

                        source_text = ", ".join(
                            map(str, pages)
                        )

                        st.success(
                            f"📄 Source page(s): {source_text}"
                        )

                        response += (
                            f"\nSource page(s): {source_text}"
                        )

                    else:

                        response = (
                            "I couldn't find relevant information "
                            "in the uploaded PDF."
                        )

                        st.warning(response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

            st.rerun()

else:

    # ---------------- WELCOME SCREEN ----------------

    st.markdown("""
    <div style="
        background:linear-gradient(120deg,#eee8ff,#f5f7ff);
        border:1px solid #e5dcff;
        border-radius:22px;
        padding:55px 25px;
        text-align:center;
        margin-top:35px;
    ">
        <div style="font-size:65px;">📚</div>
        <h1 style="color:#38236f;">Welcome to Datheon AI</h1>
        <p style="color:#716b86;font-size:16px;">
            Your intelligent PDF reading and question-answering workspace.
        </p>
        <p style="color:#8064d8;font-weight:600;">
            Upload a PDF from the sidebar to get started.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ✨ What you can do")

    a, b, c = st.columns(3)

    with a:
        st.markdown("#### 📄 Read PDFs")
        st.caption("Upload and explore PDF documents.")

    with b:
        st.markdown("#### 🔍 Semantic Search")
        st.caption("Find relevant document passages.")

    with c:
        st.markdown("#### 💬 Chat")
        st.caption("Ask questions and view source pages.")
