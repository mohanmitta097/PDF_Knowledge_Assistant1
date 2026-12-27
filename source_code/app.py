import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

load_dotenv()

st.set_page_config(page_title="PDF Knowledge Assistant", page_icon="📄", layout="wide")
st.title("📄 PDF Knowledge Assistant (RAG)")
st.caption("Upload a PDF and ask questions grounded strictly in the document.")

api_key = os.getenv("GOOGLE_API_KEY") or st.sidebar.text_input(
    "Google Gemini API Key", type="password"
)


def build_vector_store(uploaded_file, key: str):
    """Extract PDF text with page metadata, chunk, embed, and store in FAISS."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        reader = PdfReader(tmp_path)
        docs = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": uploaded_file.name, "page": idx},
                    )
                )

        if not docs:
            return None

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(docs)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=key,
        )
        return FAISS.from_documents(chunks, embeddings)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def answer_question(vector_store: FAISS, question: str, key: str):
    """Retrieve relevant chunks and generate a strictly grounded answer."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(question)

    context_blocks = []
    sources = []
    for doc in relevant_docs:
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "Document")
        context_blocks.append(f"[{source} - Page {page}]\n{doc.page_content}")
        sources.append(f"{source} (Page {page})")

    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a helpful document assistant.
Answer the user's question using ONLY the context provided below.
Rules:
1. If the answer is not present in the context, respond EXACTLY with:
   "I could not find the answer to that question in the provided document."
2. Do not use outside knowledge or guess.
3. Keep the answer concise and cite the page number(s) used.

Context:
{context}

Question: {question}
Answer:"""

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.0,
        google_api_key=key,
    )
    response = llm.invoke(prompt)
    unique_sources = sorted(set(sources))
    return response.content, unique_sources, relevant_docs


uploaded_pdf = st.sidebar.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_pdf and api_key:
    file_id = f"{uploaded_pdf.name}_{uploaded_pdf.size}"
    if st.session_state.get("indexed_file_id") != file_id:
        with st.spinner("Processing and indexing PDF..."):
            store = build_vector_store(uploaded_pdf, api_key)
            if store is None:
                st.error("No extractable text found in this PDF (it may be a scanned image).")
            else:
                st.session_state["vector_store"] = store
                st.session_state["indexed_file_id"] = file_id
                st.sidebar.success(f"Indexed: {uploaded_pdf.name}")

if "vector_store" in st.session_state and api_key:
    question = st.text_input("Ask a question about your PDF:")
    if question:
        with st.spinner("Searching document and generating answer..."):
            answer, sources, docs = answer_question(
                st.session_state["vector_store"], question, api_key
            )

        st.subheader("Answer")
        st.write(answer)

        if "could not find the answer" not in answer.lower():
            st.subheader("Sources Referenced")
            for src in sources:
                st.markdown(f"- {src}")

        with st.expander("View Retrieved Passages"):
            for i, d in enumerate(docs, start=1):
                st.markdown(f"**Chunk {i} — Page {d.metadata.get('page', '?')}**")
                st.text(d.page_content[:500] + ("..." if len(d.page_content) > 500 else ""))
else:
    st.info("Enter your Gemini API key and upload a PDF in the sidebar to begin.")
