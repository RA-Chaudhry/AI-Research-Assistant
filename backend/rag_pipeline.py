import hashlib
import json
import os
import pickle
import re
import time
from typing import Callable, List, Optional

import fitz
import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from backend.database import PDFDatabase

load_dotenv()


ProgressCallback = Optional[Callable[[int, str], None]]


def detect_mode(query: str) -> str:
    """
    Returns: 'exact' | 'explain' | 'flex'
    """
    lowered = (query or "").lower()
    exact_triggers = [
        "exact",
        "definition",
        "kya likha hai",
        "book se",
        "page number",
        "verbatim",
    ]
    explain_triggers = [
        "explain",
        "why",
        "how",
        "samjhao",
        "difference",
    ]

    if any(trigger in lowered for trigger in exact_triggers):
        return "exact"
    if any(trigger in lowered for trigger in explain_triggers):
        return "explain"
    return "flex"


class ConversationBufferMemory:
    def __init__(self, memory_key="chat_history", return_messages=True, output_key="answer"):
        self.memory_key = memory_key
        self.return_messages = return_messages
        self.output_key = output_key
        self._history = []

    def add_user_message(self, content):
        self._history.append({"role": "user", "content": content, "type": "human"})

    def add_ai_message(self, content):
        self._history.append({"role": "assistant", "content": content, "type": "ai"})

    def clear(self):
        self._history = []

    @property
    def chat_memory(self):
        return self

    @property
    def messages(self):
        class Message:
            def __init__(self, msg_dict):
                self.type = msg_dict.get("type", "human" if msg_dict["role"] == "user" else "ai")
                self.content = msg_dict["content"]

        return [Message(msg) for msg in self._history]

    def load_memory_variables(self, inputs):
        return {"chat_history": self._history}

    def save_context(self, inputs, outputs):
        if "question" in inputs:
            self.add_user_message(inputs["question"])
        if "answer" in outputs:
            self.add_ai_message(outputs["answer"])


class FastLocalEmbeddings(Embeddings):
    """Fast local embeddings with persistent cache."""

    def __init__(self):
        self.model_name = "paraphrase-MiniLM-L3-v2"
        device = "cuda" if os.getenv("USE_CUDA_EMBEDDINGS", "").lower() in {"1", "true", "yes"} else "cpu"
        self.model = SentenceTransformer(self.model_name, device=device)
        self.model.max_seq_length = 256
        self.cache_dir = "./embedding_cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_file = os.path.join(self.cache_dir, "embeddings.pkl")
        self.embedding_cache = {}
        self._load_cache()

    def _load_cache(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "rb") as f:
                    self.embedding_cache = pickle.load(f)
            except Exception:
                self.embedding_cache = {}

    def _save_cache(self):
        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump(self.embedding_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            print(f"Warning: could not save embedding cache: {e}")

    def _hash_text(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()

    def _normalize(self, vector):
        vec = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return vec / norm

    def embed_documents(
        self,
        texts: List[str],
        progress_callback: ProgressCallback = None,
        start_percent: int = 0,
        end_percent: int = 100,
    ):
        results = [None] * len(texts)
        uncached = []
        uncached_indices = []

        for i, text in enumerate(texts):
            text_hash = self._hash_text(text)
            cached = self.embedding_cache.get(text_hash)
            if cached is not None:
                results[i] = cached
            else:
                uncached.append(text)
                uncached_indices.append(i)

        if not uncached:
            if progress_callback:
                progress_callback(end_percent, "Embeddings ready from cache")
            return results

        batch_size = min(64, max(8, len(uncached)))
        total_batches = (len(uncached) + batch_size - 1) // batch_size

        for batch_number, start in enumerate(range(0, len(uncached), batch_size), start=1):
            batch_texts = uncached[start : start + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            for offset, embedding in enumerate(batch_embeddings):
                text = batch_texts[offset]
                result_index = uncached_indices[start + offset]
                value = embedding.tolist()
                self.embedding_cache[self._hash_text(text)] = value
                results[result_index] = value

            if progress_callback:
                batch_progress = start_percent + int(((batch_number / total_batches) * (end_percent - start_percent)))
                progress_callback(batch_progress, f"Embedded batch {batch_number}/{total_batches}")

        self._save_cache()
        return results

    def embed_query(self, text: str):
        text_hash = self._hash_text(text)
        cached = self.embedding_cache.get(text_hash)
        if cached is not None:
            return cached

        embedding = self.model.encode(
            [text],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        value = embedding.tolist()
        self.embedding_cache[text_hash] = value
        self._save_cache()
        return value


class ConversationManager:
    def __init__(self):
        self.sessions = {}
        self.storage_path = "./conversation_history/"
        os.makedirs(self.storage_path, exist_ok=True)

    def get_memory(self, session_id: str):
        if session_id not in self.sessions:
            memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer",
            )
            self.sessions[session_id] = memory
            self._load_history(session_id, memory)
        return self.sessions[session_id]

    def _load_history(self, session_id: str, memory):
        file_path = os.path.join(self.storage_path, f"{session_id}.json")
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    history = json.load(f)
                for msg in history:
                    if msg.get("type") == "human" or msg.get("role") == "user":
                        memory.add_user_message(msg.get("content", ""))
                    else:
                        memory.add_ai_message(msg.get("content", ""))
            except Exception as e:
                print(f"Warning: could not load session history: {e}")

    def save_history(self, session_id: str):
        memory = self.sessions.get(session_id)
        if not memory:
            return

        messages = []
        for msg in memory._history:
            messages.append(
                {
                    "type": msg.get("type", "human" if msg["role"] == "user" else "ai"),
                    "role": msg["role"],
                    "content": msg["content"],
                }
            )

        file_path = os.path.join(self.storage_path, f"{session_id}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(messages, f, indent=2, ensure_ascii=False)

    def clear_history(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]
        file_path = os.path.join(self.storage_path, f"{session_id}.json")
        if os.path.exists(file_path):
            os.remove(file_path)

    def get_chat_history(self, session_id: str) -> list:
        memory = self.get_memory(session_id)
        return [{"role": msg["role"], "content": msg["content"]} for msg in memory._history]


class QueryRewriter:
    def __init__(self, groq_api_key: str = None):
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=groq_api_key or os.getenv("GROQ_API_KEY"),
            temperature=0.1,
        )

    def needs_rewrite(self, question: str, chat_history: list) -> bool:
        if not chat_history:
            return False
        lowered = question.lower()
        patterns = [
            r"\b(it|this|that|these|those)\b",
            r"\b(compare|comparison|same|previous|before|after)\b",
            r"\b(iska|iske|isse|yeh|woh)\b",
        ]
        return any(re.search(pattern, lowered) for pattern in patterns)

    def rewrite(self, question: str, chat_history: list) -> str:
        if not self.needs_rewrite(question, chat_history):
            return question

        history_text = ""
        for msg in chat_history[-6:]:
            role = "User" if msg["role"] == "human" else "Assistant"
            history_text += f"{role}: {msg['content']}\n"

        prompt = f"""Rewrite the follow-up question so it can be understood without chat history.

Conversation history:
{history_text}

Follow-up question:
{question}

Return only the rewritten question."""

        try:
            response = self.llm.invoke(prompt)
            rewritten = response.content.strip()
            return rewritten[:500] if rewritten else question
        except Exception as e:
            print(f"Warning: query rewrite failed: {e}")
            return question


class OptimizedRAG:
    def __init__(self):
        self.db = PDFDatabase()
        self.current_pdf_id = None
        self.current_pdf_name = None
        self.embeddings = None
        self.llm = None
        self.conv_manager = ConversationManager()
        self.query_rewriter = None
        self.active_chunks = []
        self.active_embeddings = None

    def _get_embeddings(self):
        if self.embeddings is None:
            self.embeddings = FastLocalEmbeddings()
        return self.embeddings

    def _get_llm(self):
        if self.llm is None:
            self.llm = ChatGroq(
                model="llama-3.1-8b-instant",
                groq_api_key=os.getenv("GROQ_API_KEY"),
                temperature=0.3,
            )
        return self.llm

    def _get_query_rewriter(self):
        if self.query_rewriter is None:
            self.query_rewriter = QueryRewriter()
        return self.query_rewriter

    def _compute_file_hash(self, file_path: str) -> str:
        digest = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _emit_progress(self, progress_callback: ProgressCallback, percent: int, message: str):
        if progress_callback:
            progress_callback(max(0, min(100, percent)), message)

    def _extract_pdf_pages(self, file_path: str, progress_callback: ProgressCallback = None):
        doc = fitz.open(file_path)
        pages = []
        total_pages = len(doc)
        try:
            for page_number, page in enumerate(doc, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append((page_number, page_text))
                if progress_callback and total_pages:
                    percent = int((page_number / total_pages) * 20)
                    self._emit_progress(progress_callback, percent, f"Extracting page {page_number}/{total_pages}")
        finally:
            doc.close()
        return pages

    def _build_documents(self, pages, file_path: str):
        documents = []
        total_text = sum(len(text) for _, text in pages)
        large_pdf = len(pages) > 80 or total_text > 1_500_000
        chunk_size = 2800 if large_pdf else 2200
        chunk_overlap = 120 if large_pdf else 180
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

        for page_number, page_text in pages:
            if len(page_text) <= chunk_size:
                chunks = [page_text]
            else:
                chunks = splitter.split_text(page_text)

            for chunk_index, chunk_text in enumerate(chunks):
                cleaned = re.sub(r"\s+\n", "\n", chunk_text).strip()
                if not cleaned:
                    continue
                documents.append(
                    Document(
                        page_content=cleaned,
                        metadata={
                            "page": page_number,
                            "chunk_index": chunk_index,
                            "source": file_path,
                        },
                    )
                )

        unique_documents = []
        seen = set()
        for doc in documents:
            key = hashlib.md5(doc.page_content.encode("utf-8", errors="ignore")).hexdigest()
            if key not in seen:
                seen.add(key)
                unique_documents.append(doc)
        return unique_documents

    def _set_active_pdf(self, pdf_id, pdf_name, chunks, embeddings):
        self.current_pdf_id = pdf_id
        self.current_pdf_name = pdf_name
        self.active_chunks = chunks
        self.active_embeddings = np.asarray(embeddings, dtype=np.float32) if embeddings else np.empty((0, 0), dtype=np.float32)

    def load_pdf_from_db(self, pdf_id, progress_callback: ProgressCallback = None):
        pdf_meta = self.db.get_pdf_by_id(pdf_id)
        if not pdf_meta:
            return False

        self._emit_progress(progress_callback, 0, f"Loading {pdf_meta['pdf_name']} from database")
        chunks, embeddings = self.db.load_pdf_embeddings(pdf_id)
        if chunks is None or embeddings is None:
            return False

        self._set_active_pdf(pdf_id, pdf_meta["pdf_name"], chunks, embeddings)
        self._emit_progress(progress_callback, 100, "PDF loaded instantly from library")
        return True

    def index_pdf(
        self,
        file_path,
        pdf_name: Optional[str] = None,
        progress_callback: ProgressCallback = None,
    ):
        start_time = time.time()
        pdf_name = pdf_name or os.path.basename(file_path)
        file_size = os.path.getsize(file_path)

        self._emit_progress(progress_callback, 0, "Calculating file hash")
        pdf_hash = self._compute_file_hash(file_path)

        duplicate_pdf_id = self.db.check_duplicate(pdf_hash)
        if duplicate_pdf_id:
            loaded = self.load_pdf_from_db(duplicate_pdf_id, progress_callback=progress_callback)
            meta = self.db.get_pdf_by_id(duplicate_pdf_id) or {}
            return {
                "status": "cached" if loaded else "error",
                "pdf_id": duplicate_pdf_id,
                "pdf_name": meta.get("pdf_name", pdf_name),
                "chunks": len(self.active_chunks) if loaded else 0,
                "pages": len({chunk["page_number"] for chunk in self.active_chunks}) if loaded else 0,
                "text_length": sum(len(chunk["content"]) for chunk in self.active_chunks) if loaded else 0,
                "time": time.time() - start_time,
            }

        self._emit_progress(progress_callback, 5, "Extracting PDF text")
        pages = self._extract_pdf_pages(file_path, progress_callback=progress_callback)
        text_length = sum(len(text) for _, text in pages)
        if not pages:
            raise ValueError("No readable text found in the PDF.")

        self._emit_progress(progress_callback, 25, "Splitting into chunks")
        documents = self._build_documents(pages, file_path)
        if not documents:
            raise ValueError("No readable text chunks found in the PDF.")

        self._emit_progress(progress_callback, 40, f"Embedding {len(documents)} chunks")
        chunk_texts = [doc.page_content for doc in documents]
        embeddings = self._get_embeddings().embed_documents(
            chunk_texts,
            progress_callback=progress_callback,
            start_percent=40,
            end_percent=90,
        )

        self._emit_progress(progress_callback, 92, "Saving to SQLite library")
        pdf_id = self.db.save_pdf_metadata(pdf_name, file_size, pdf_hash)
        self.db.save_embeddings(pdf_id, documents, embeddings)

        chunks, stored_embeddings = self.db.load_pdf_embeddings(pdf_id)
        self._set_active_pdf(pdf_id, pdf_name, chunks, stored_embeddings)

        elapsed = time.time() - start_time
        self._emit_progress(progress_callback, 100, "Indexing complete")
        return {
            "status": "indexed",
            "pdf_id": pdf_id,
            "pdf_name": pdf_name,
            "time": elapsed,
            "chunks": len(documents),
            "pages": len(pages),
            "text_length": text_length,
            "file_hash": pdf_hash,
        }

    def process_pdf_optimized(self, file_path, pdf_name: Optional[str] = None, progress_callback: ProgressCallback = None):
        return self.index_pdf(file_path, pdf_name=pdf_name, progress_callback=progress_callback)

    def _search_documents(self, query: str, k: int = 4):
        if not self.active_chunks or self.active_embeddings is None or len(self.active_chunks) == 0:
            return []

        query_vector = np.asarray(self._get_embeddings().embed_query(query), dtype=np.float32)
        if self.active_embeddings.ndim == 1:
            self.active_embeddings = self.active_embeddings.reshape(1, -1)

        scores = np.dot(self.active_embeddings, query_vector)
        top_indices = np.argsort(scores)[::-1][:k]
        docs = []
        for idx in top_indices:
            if idx < 0 or idx >= len(self.active_chunks):
                continue
            chunk = self.active_chunks[idx]
            docs.append(
                Document(
                    page_content=chunk["content"],
                    metadata={
                        "page": chunk.get("page_number", 0),
                        "chunk_id": chunk.get("chunk_index", idx),
                    },
                )
            )
        return docs

    def _llm_error_message(self, error: Exception) -> str:
        text = str(error)
        if "organization_restricted" in text or "Organization has been restricted" in text:
            return (
                "The Groq API key in this environment is restricted for this organization. "
                "Please verify `GROQ_API_KEY` access or switch to an allowed model/key."
            )
        if "401" in text or "unauthorized" in text.lower():
            return "The API key is missing or unauthorized. Please check `GROQ_API_KEY`."
        return f"LLM error: {text}"

    def get_answer(self, question: str, session_id: str = "default"):
        if not self.active_chunks:
            return "Please upload or load a PDF first.", [], session_id

        start = time.time()
        memory = self.conv_manager.get_memory(session_id)
        chat_history = self.conv_manager.get_chat_history(session_id)
        mode = detect_mode(question)
        rewritten_question = self._get_query_rewriter().rewrite(question, chat_history)

        docs = self._search_documents(rewritten_question, k=4)
        if not docs and rewritten_question != question:
            docs = self._search_documents(question, k=4)
        if not docs:
            return "Not found in book", [], session_id

        context = "\n\n---\n\n".join([doc.page_content[:1600] for doc in docs])

        if mode == "exact":
            prompt = f"""You are a strict document extractor.

Use ONLY the provided context.

RULES:
- Return ONLY exact text from context
- Do NOT rephrase or explain
- Preserve original wording exactly
- If not found: return "Not found in book"

CONTEXT:
{context}

QUESTION:
{question}
"""
        elif mode == "explain":
            prompt = f"""You are a teacher explaining using ONLY the given context.

RULES:
- Use ONLY context information
- Explain in simple language
- Do NOT add outside knowledge
- Keep answer concise and structured

CONTEXT:
{context}

QUESTION:
{question}
"""
        else:
            prompt = f"""Answer using ONLY the provided context.

Rules:
- Keep answer short and relevant
- Do NOT over-explain
- Do NOT hallucinate
- If not found: "Not found in book"

CONTEXT:
{context}

QUESTION:
{question}
"""

        try:
            response = self._get_llm().invoke(prompt)
            answer = response.content
        except Exception as e:
            print(f"Warning: Groq API error: {e}")
            answer = self._llm_error_message(e)

        memory.add_user_message(question)
        memory.add_ai_message(answer)
        self.conv_manager.save_history(session_id)

        sources = [doc.metadata.get("page", doc.metadata.get("chunk_id", 0)) for doc in docs]
        elapsed = time.time() - start
        print(f"Query time: {elapsed:.2f}s | session: {session_id}")
        return answer, sources, session_id

    def clear_conversation(self, session_id: str = "default"):
        self.conv_manager.clear_history(session_id)

    def get_chat_history(self, session_id: str = "default") -> list:
        return self.conv_manager.get_chat_history(session_id)

    def delete_pdf(self, pdf_id):
        deleted = self.db.delete_pdf(pdf_id)
        if deleted and self.current_pdf_id == pdf_id:
            self.current_pdf_id = None
            self.current_pdf_name = None
            self.active_chunks = []
            self.active_embeddings = None
        return deleted

    def get_pdf_library(self):
        return self.db.get_all_pdfs()

    def get_db_stats(self):
        return self.db.get_stats()


def create_ui():
    import streamlit as st

    st.set_page_config(page_title="Conversational RAG Assistant", layout="wide")
    st.title("Conversational Document Assistant")
    st.caption("Powered by Groq LLM + SQLite library + Fast Local Embeddings + Conversation Memory")

    if "rag" not in st.session_state:
        st.session_state.rag = OptimizedRAG()

    if "session_id" not in st.session_state:
        import uuid

        st.session_state.session_id = str(uuid.uuid4())[:8]

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Session Info")
        st.info(f"Session ID: `{st.session_state.session_id}`")

    st.subheader("Conversation")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                st.caption(f"Sources: Page {', '.join(map(str, message['sources']))}")

    if prompt := st.chat_input("Ask anything about your document..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.rag.get_answer(prompt, st.session_state.session_id)
                answer = result["answer"] if isinstance(result, dict) else result[0]
                sources = result["sources"] if isinstance(result, dict) else result[1]
                st.markdown(answer)
                if sources:
                    st.caption(f"Sources: Page {', '.join(map(str, sources))}")

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})


if __name__ == "__main__":
    create_ui()
