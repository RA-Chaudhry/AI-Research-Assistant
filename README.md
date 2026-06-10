# AI Research Assistant

A local Streamlit-based PDF research assistant that supports PDF ingestion, retrieval, conversational Q&A, and report generation.

## Project Overview

- `main.py`: Streamlit application entry point.
- `backend/`: Backend logic for RAG pipeline, PDF database, vector store, agent, and session history.
- `conversation_history/`: Stored chat session history.
- `chroma_db/`: Persistent Chroma vector database for document search.
- `embedding_cache/`: Cached embeddings for faster reuse.
- `reports/`: Generated report files and metadata.
- `pdf_library.db`: SQLite database storing PDF metadata and chunks.
- `utils/`: Helper utilities for PDF/document loading.

## Requirements

This project uses a Python virtual environment located in `assistant/`.

Required packages include:

- `streamlit`
- `dotenv`
- `langchain-core`
- `langchain-groq`
- `langchain-text-splitters`
- `langchain-google-genai`
- `langchain-community`
- `sentence-transformers`
- `fitz` (PyMuPDF)
- `numpy`

> Note: The exact package list may vary depending on the installed environment.

## Run Instructions

1. Open a terminal at the project root.
2. Activate the virtual environment:
   - PowerShell: `& .\assistant\Scripts\Activate.ps1`
   - Command Prompt: `.
assistant\Scripts\activate.bat`
3. Run the Streamlit app:
   - `python -m streamlit run main.py`
4. Open the app in your browser at `http://localhost:8501`.

## Cleanup Notes

- The project includes generated runtime data in `chroma_db/`, `conversation_history/`, `embedding_cache/`, and `reports/`.
- These folders are useful for app state and should not be deleted unless you want to reset the project.

## Recommended Next Steps

- Add a `requirements.txt` file from your environment for reproducibility.
- Optionally move the virtual environment out of the repo to reduce repo size.
- Keep `.gitignore` updated for generated files and local runtime state.
