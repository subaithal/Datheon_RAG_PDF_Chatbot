
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

st.set_page_config(
    page_title="Datheon | AI PDF Assistant",
    page_icon="📚",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#f8f7ff,#eef2ff);
}

header {visibility: hidden;}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg,#5425c5,#7864ed,#3995ed);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(85,55,180,0.18);
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #f0eaff;
    font-size: 16px;
}

.upload-card {
    background: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #e5ddff;
    margin-bottom: 20px;
}

.info-card {
    background: white;
    border: 1px solid #e7e1ff;
    border-radius: 15px;
    padding: 18px;
    margin-bottom: 12px;
}

.stButton button {
    background: linear-gradient(90deg,#6236cf,#8170ef);
    color: white;
    border: none;
    border-radius: 10px;
}

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e9e4fa;
    border-radius: 15px;
    padding: 12px;
    margin-bottom: 12px;
}

h2, h3 {
    color: #39247d;
}

footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📚 Datheon AI</h1>
    <h3 style="color:white;">Your Intelligent PDF Assistant</h3>
    <p>Upload documents. Ask questions. Discover answers instantly.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## ✨ Datheon AI")
    st.caption("Your document intelligence assistant")
    st.divider()

    st.markdown("### 🚀 Features")
    st.markdown("""
    - 📄 PDF Document Reading
    - 🧠 Semantic Search
    - 💬 Interactive Chat
    - 🔎 Relevant Information
    - 📌 Source Page References
    """)

    st.divider()
    st.markdown("### ⚙️ Technology")
    st.caption("Python • Streamlit • FAISS")
    st.caption("Sentence Transformers • PyPDF")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Developed by Subaithal S")

# ---------------- MODEL ----------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_embedding_model()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- PDF UPLOAD ----------------

st.markdown("## 📄 Upload Your Document")

st.markdown("""
<div class="upload-card">
    <h3>📥 Start with your PDF</h3>
    <p>Upload a PDF document to explore its content using AI-powered semantic search.</p>
</div>
""", unsafe_allow_html=True)

uploaded_pdf = st.file_uploader(
    "Choose your PDF document",
    type=["pdf"],
    help="Upload a PDF file to start chatting."
)

# ---------------- PROCESS PDF ----------------

if uploaded_pdf:

    reader = PdfReader(uploaded_pdf)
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
        st.error("No readable text found in this PDF.")
        st.stop()

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    st.success("✅ Your document is ready!")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📄 Total Pages", len(reader.pages))

    with col2:
        st.metric("🧩 Text Chunks", len(chunks))

    with col3:
        st.metric("🔎 Search Results", "Top 3")

    st.divider()

    st.markdown("## 💬 Chat with Your PDF")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "✨ Ask anything about your PDF..."
    )

    if question:

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        q_vector = model.encode(
            [question],
            normalize_embeddings=True
        ).astype("float32")

        k = min(3, len(chunks))
        scores, indices = index.search(q_vector, k)

        answer_parts = []
        source_pages = []

        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and score > 0.15:
                answer_parts.append(chunks[idx])
                source_pages.append(chunk_sources[idx])

        with st.chat_message("assistant"):

            if answer_parts:

                st.markdown("### ✨ Relevant Information")

                for i, part in enumerate(answer_parts, 1):
                    st.markdown(f"""
                    <div class="info-card">
                        <b>📌 Result {i}</b><br><br>
                        {part}
                    </div>
                    """, unsafe_allow_html=True)

                pages = sorted(set(source_pages))

                source_text = ", ".join(map(str, pages))

                st.info(f"📄 Source Page(s): {source_text}")

                response = (
                    "**Relevant information from your PDF:**\n\n"
                    + "\n\n---\n\n".join(answer_parts)
                    + "\n\nSource page(s): " + source_text
                )

            else:

                response = (
                    "I couldn't find relevant information "
                    "in the uploaded PDF."
                )

                st.warning(response)

        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )

else:

    st.info(
        "👋 Welcome! Upload a PDF document above "
        "to begin chatting with your AI assistant."
    )

    st.markdown("""
    <div class="info-card">
        <h3>💡 How it works</h3>
        <p>1. Upload your PDF document.</p>
        <p>2. The document is split into text chunks.</p>
        <p>3. Semantic embeddings are generated.</p>
        <p>4. FAISS searches for relevant content.</p>
        <p>5. Explore the retrieved information through chat.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.caption("© 2026 Datheon AI | Intelligent Document Assistant")
