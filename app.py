import hashlib, os, tempfile
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
st.set_page_config(page_title="AI Knowledge Base", page_icon="📚", layout="wide")
DB_DIR=os.getenv("CHROMA_DB_DIR","./chroma_db")
COLLECTION=os.getenv("CHROMA_COLLECTION","knowledge_base")

st.title("📚 AI-Powered Knowledge Base")
st.caption("Ask questions about your PDFs and get grounded answers with page citations.")

def api_key():
    return os.getenv("OPENAI_API_KEY") or st.session_state.get("api_key","")

def vectorstore(key):
    return Chroma(collection_name=COLLECTION, persist_directory=DB_DIR,
                  embedding_function=OpenAIEmbeddings(api_key=key, model="text-embedding-3-small"))

def index_pdf(upload, key):
    data=upload.getvalue()
    digest=hashlib.sha256(data).hexdigest()
    with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as f:
        f.write(data); path=f.name
    try:
        pages=PyPDFLoader(path).load()
    finally:
        Path(path).unlink(missing_ok=True)
    if not pages: raise ValueError("No readable text found. Scanned PDFs may need OCR.")
    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=150)
    chunks=splitter.split_documents(pages)
    for doc in chunks:
        doc.metadata.update({"source":Path(upload.name).name,
                             "page":int(doc.metadata.get("page",0))+1,
                             "source_id":digest})
    db=vectorstore(key)
    try: db.delete(where={"source_id":digest})
    except Exception: pass
    db.add_documents(chunks)
    return len(pages),len(chunks)

def answer_question(question,key,k,model,temperature):
    docs=vectorstore(key).similarity_search(question,k=k)
    if not docs: return "No relevant passages found. Upload and index PDFs first.",[]
    context=[]; sources=[]; seen=set()
    for doc in docs:
        name=doc.metadata.get("source","Unknown PDF")
        page=doc.metadata.get("page","?")
        context.append(f"[Source: {name}, page {page}]\n{doc.page_content}")
        if (name,page) not in seen:
            sources.append((name,page)); seen.add((name,page))
    prompt=ChatPromptTemplate.from_messages([
      ("system","""You are a careful research assistant. Answer ONLY from the supplied context.
If the context is insufficient, say so. Never invent facts or citations.
Cite supporting claims inline exactly as [Source: filename.pdf, p. 3]."""),
      ("human","Question: {question}\n\nRetrieved context:\n{context}\n\nGive a clear answer with citations.")
    ])
    result=(prompt | ChatOpenAI(model=model,temperature=temperature,api_key=key)).invoke(
        {"question":question,"context":"\n\n---\n\n".join(context)})
    return result.content,sources

with st.sidebar:
    st.header("Settings")
    entered=st.text_input("OpenAI API key",type="password")
    if entered: st.session_state["api_key"]=entered
    key=api_key()
    model=st.selectbox("Chat model",["gpt-4o-mini","gpt-4.1-mini","gpt-4o"])
    temperature=st.slider("Temperature",0.0,1.0,0.2,0.1)
    k=st.slider("Retrieved chunks",2,10,4)
    st.caption("Embeddings: text-embedding-3-small")
    st.caption("Vector store: persistent local ChromaDB")

chat,upload,about=st.tabs(["💬 Ask Knowledge Base","📄 Upload & Index PDFs","ℹ️ About"])
with upload:
    st.subheader("Add PDF documents")
    files=st.file_uploader("Choose PDF files",type=["pdf"],accept_multiple_files=True)
    if st.button("Index uploaded PDFs",type="primary",disabled=not files):
        if not key: st.error("Enter your OpenAI API key in the sidebar.")
        else:
            bar=st.progress(0)
            for i,pdf in enumerate(files):
                try:
                    pages,chunks=index_pdf(pdf,key)
                    st.success(f"{pdf.name}: {pages} pages processed into {chunks} chunks.")
                except Exception as e: st.error(f"{pdf.name}: {e}")
                bar.progress((i+1)/len(files))
            st.info("Indexing finished.")

with chat:
    st.subheader("Ask a question")
    st.info("Answers are based on retrieved PDF passages. Verify important claims in the original document.")
    if "messages" not in st.session_state: st.session_state.messages=[]
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources used"):
                    for name,page in msg["sources"]: st.markdown(f"- **{name}**, page **{page}**")
    question=st.chat_input("Ask something about your indexed PDFs...")
    if question:
        st.session_state.messages.append({"role":"user","content":question})
        with st.chat_message("user"): st.markdown(question)
        with st.chat_message("assistant"):
            if not key: result="Please enter your OpenAI API key in the sidebar."; sources=[]
            else:
                try:
                    with st.spinner("Retrieving passages and generating answer..."):
                        result,sources=answer_question(question,key,k,model,temperature)
                except Exception as e: result=f"An error occurred: {e}"; sources=[]
            st.markdown(result)
            if sources:
                with st.expander("Retrieved source details"):
                    for name,page in sources: st.markdown(f"- **{name}**, page **{page}**")
        st.session_state.messages.append({"role":"assistant","content":result,"sources":sources})

with about:
    st.subheader("RAG workflow")
    st.markdown("""
1. Upload PDFs.
2. PyPDF extracts text and page metadata.
3. LangChain splits text into overlapping chunks.
4. OpenAI embeddings convert chunks into vectors.
5. ChromaDB stores vectors and metadata persistently.
6. Similar passages are retrieved for each question.
7. The language model answers from retrieved context and cites filename and page.

Scanned/image-only PDFs may need OCR. Answers can be incomplete or incorrect; verify important claims in the original documents.
""")
