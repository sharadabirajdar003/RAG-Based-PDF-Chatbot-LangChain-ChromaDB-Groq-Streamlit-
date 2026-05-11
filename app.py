import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import tempfile

st.set_page_config(page_title="RAG Chatbot", page_icon="📄", layout="centered")
st.title("📄 RAG Chatbot — Chat with your PDF")
st.caption("Upload a PDF and ask questions about it.")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    GROQ_API_KEY = st.text_input("Enter your Groq API key", type="password")
    if not GROQ_API_KEY:
        st.info("Get a free key at https://console.groq.com")
        st.stop()

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and st.session_state.qa_chain is None:
    with st.spinner("Reading and indexing your PDF..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile", temperature=0.2)
        prompt_template = """You are a helpful assistant. Use the context below to answer the question.
If you don't know the answer from the context, say "I don't have enough information in the document."

Context:
{context}

Question: {question}

Answer:"""
        prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=llm, chain_type="stuff", retriever=retriever,
            chain_type_kwargs={"prompt": prompt}, return_source_documents=True)
    st.success(f"Indexed {len(chunks)} chunks from your PDF. Ask away!")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask a question about your PDF..."):
    if st.session_state.qa_chain is None:
        st.warning("Please upload a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.qa_chain({"query": question})
                answer = result["result"]
                sources = result["source_documents"]
            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for i, doc in enumerate(sources, 1):
                        page = doc.metadata.get("page", "?")
                        st.markdown(f"**Chunk {i} — Page {page + 1}**")
                        st.caption(doc.page_content[:300] + "...")
        st.session_state.messages.append({"role": "assistant", "content": answer})
