# AI-Powered Knowledge Base (RAG)

A Python + Streamlit RAG app for PDF research papers and company documents. It extracts text, chunks it with LangChain, embeds and stores chunks in ChromaDB, retrieves relevant passages, and answers with filename/page citations.

## Features
- Multi-PDF upload and indexing
- PyPDF text extraction with page metadata
- LangChain chunking with overlap
- OpenAI `text-embedding-3-small` embeddings
- Persistent local ChromaDB vector store
- Grounded chat answers with inline source citations
- Configurable chat model, temperature, and retrieval count

## Requirements
Python 3.10 or 3.11 recommended, OpenAI API key with API access, and internet connectivity.

## Windows / VS Code setup
1. Extract the ZIP and open the `ai-knowledge-base` folder in VS Code.
2. Open Terminal > New Terminal.
3. Run `python -m venv .venv`
4. Activate: `\.venv\\Scripts\\Activate.ps1`
   - If blocked, use Command Prompt: `\.venv\\Scripts\\activate.bat`
   - Or run once in PowerShell: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
5. Install: `python -m pip install --upgrade pip` then `pip install -r requirements.txt`
6. Copy `.env.example` to `.env` and put your key in `OPENAI_API_KEY=...`. Never upload `.env`.
7. Run: `python -m streamlit run app.py`
8. Open the local URL shown in the terminal (usually `http://localhost:8501`).
9. Upload PDFs, click **Index uploaded PDFs**, then ask questions in the chat tab.

## How RAG works
PDF text and page metadata are extracted, split into chunks, embedded, and stored in ChromaDB. A question retrieves the most relevant chunks. Those passages are sent to the chat model with instructions to answer only from the retrieved context and cite the original PDF and page.

## GitHub submission
Create a repository such as `AI-Powered-Knowledge-Base`. Upload the contents of this folder, not the ZIP itself. Include `app.py`, `requirements.txt`, `README.md`, `.env.example`, `.gitignore`, `screenshots/`, and `sample_outputs/`. Never upload `.env`, `.venv/`, or `chroma_db/`.

## Optional deployment
Deploy using Streamlit Community Cloud and add `OPENAI_API_KEY` under the app's Secrets settings. Do not commit API keys.

## Limitations
- Scanned/image-only PDFs may require OCR before ingestion.
- Verify important answers against the original PDF.
- OpenAI API usage may incur charges.
- ChromaDB data is local and is not included in the GitHub repository.
