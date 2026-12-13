import os
import hashlib
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAI

st.set_page_config(page_title="PDF RAG Chat", page_icon="📚", layout="wide")

PERSIST_ROOT = "./chroma_db"

PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}

Answer:"""


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def get_llm(api_key: str, model: str, temperature: float):
    return GoogleGenerativeAI(model=model, google_api_key=api_key, temperature=temperature)


def build_vectorstore(file_bytes: bytes, chunk_size: int, chunk_overlap: int):
    """Load PDF -> chunk -> embed -> Chroma. One collection per (file, chunk settings)."""
    key = hashlib.md5(file_bytes + f"{chunk_size}-{chunk_overlap}".encode()).hexdigest()
    collection = f"pdf_{key}"
    persist_dir = os.path.join(PERSIST_ROOT, collection)
    embeddings = get_embeddings()

    # Reuse existing index if already built
    if os.path.isdir(persist_dir) and os.listdir(persist_dir):
        vs = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        return vs, None, None

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(pages)

    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection,
        persist_directory=persist_dir,
    )
    return vs, len(pages), len(chunks)


def answer(question: str, vs, llm, k: int):
    docs = vs.as_retriever(search_kwargs={"k": k}).invoke(question)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    reply = llm.invoke(PROMPT.format(context=context, question=question))
    return reply, docs


# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Gemini API key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Or set the GEMINI_API_KEY env var.",
    )
    model = st.selectbox("Model", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

    st.subheader("Chunking")
    chunk_size = st.slider("Chunk size", 200, 2000, 500, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 100, 10)
    k = st.slider("Top-K retrieval", 1, 10, 3)

    st.subheader("Document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- main ----------
st.title("📚 Chat with your PDF (RAG)")
st.caption("HuggingFace MiniLM embeddings · Chroma · Gemini")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_key" not in st.session_state:
    st.session_state.doc_key = None

if uploaded is None:
    st.info("Upload a PDF from the sidebar to get started.")
    st.stop()
if not api_key:
    st.warning("Enter your Gemini API key in the sidebar.")
    st.stop()
if chunk_overlap >= chunk_size:
    st.error("Chunk overlap must be smaller than chunk size.")
    st.stop()

file_bytes = uploaded.getvalue()
doc_key = (uploaded.name, hashlib.md5(file_bytes).hexdigest(), chunk_size, chunk_overlap)

if st.session_state.doc_key != doc_key:
    with st.spinner("Indexing document (first time only)..."):
        vs, n_pages, n_chunks = build_vectorstore(file_bytes, chunk_size, chunk_overlap)
    st.session_state.vs = vs
    st.session_state.doc_key = doc_key
    st.session_state.messages = []
    if n_pages is not None:
        st.success(f"Indexed {n_pages} pages → {n_chunks} chunks")
    else:
        st.success("Loaded existing index from disk")

llm = get_llm(api_key, model, temperature)

# replay history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander(f"Sources ({len(m['sources'])})"):
                for s in m["sources"]:
                    st.markdown(f"**Page {s['page']}**")
                    st.caption(s["text"])

if question := st.chat_input("Ask something about the document..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply, docs = answer(question, st.session_state.vs, llm, k)
            except Exception as e:
                reply, docs = f"❌ Error: {e}", []
        st.markdown(reply)
        sources = [
            {"page": d.metadata.get("page", 0) + 1, "text": d.page_content[:400]}
            for d in docs
        ]
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for s in sources:
                    st.markdown(f"**Page {s['page']}**")
                    st.caption(s["text"])

    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources})
