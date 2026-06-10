import os
import pickle
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime


class PDFDatabase:
    def __init__(self, db_path="pdf_library.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._create_tables()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _create_tables(self):
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pdf_metadata (
                    pdf_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pdf_name TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    pdf_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pdf_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pdf_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (pdf_id) REFERENCES pdf_metadata(pdf_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pdf_metadata_hash ON pdf_metadata(pdf_hash)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pdf_chunks_pdf_id ON pdf_chunks(pdf_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pdf_chunks_chunk_index ON pdf_chunks(pdf_id, chunk_index)"
            )

    def save_pdf_metadata(self, pdf_name, file_size, pdf_hash):
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO pdf_metadata (pdf_name, file_size, pdf_hash, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    pdf_name,
                    file_size,
                    pdf_hash,
                    datetime.utcnow().isoformat(),
                    datetime.utcnow().isoformat(),
                ),
            )
            return cursor.lastrowid

    def save_embeddings(self, pdf_id, chunks, embeddings):
        rows = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            page_number = chunk.metadata.get("page") if hasattr(chunk, "metadata") else None
            rows.append(
                (
                    pdf_id,
                    idx,
                    page_number,
                    chunk.page_content if hasattr(chunk, "page_content") else str(chunk),
                    pickle.dumps(embedding, protocol=pickle.HIGHEST_PROTOCOL),
                )
            )

        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO pdf_chunks (pdf_id, chunk_index, page_number, content, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute(
                "UPDATE pdf_metadata SET updated_at = ? WHERE pdf_id = ?",
                (datetime.utcnow().isoformat(), pdf_id),
            )

    def load_pdf_embeddings(self, pdf_id):
        with self._connect() as conn:
            meta = conn.execute(
                "SELECT pdf_id, pdf_name, file_size, pdf_hash, created_at, updated_at FROM pdf_metadata WHERE pdf_id = ?",
                (pdf_id,),
            ).fetchone()
            if not meta:
                return None, None

            rows = conn.execute(
                """
                SELECT chunk_index, page_number, content, embedding
                FROM pdf_chunks
                WHERE pdf_id = ?
                ORDER BY chunk_index ASC
                """,
                (pdf_id,),
            ).fetchall()

        chunks = []
        embeddings = []
        for row in rows:
            chunks.append(
                {
                    "chunk_index": row["chunk_index"],
                    "page_number": row["page_number"],
                    "content": row["content"],
                }
            )
            embeddings.append(pickle.loads(row["embedding"]))

        return chunks, embeddings

    def get_pdf_by_id(self, pdf_id):
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT pdf_id, pdf_name, file_size, pdf_hash, created_at, updated_at
                FROM pdf_metadata
                WHERE pdf_id = ?
                """,
                (pdf_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_all_pdfs(self):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.pdf_id, m.pdf_name, m.file_size, m.pdf_hash, m.created_at, m.updated_at,
                       COUNT(c.chunk_id) AS chunk_count
                FROM pdf_metadata m
                LEFT JOIN pdf_chunks c ON c.pdf_id = m.pdf_id
                GROUP BY m.pdf_id
                ORDER BY m.updated_at DESC, m.pdf_id DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_pdf(self, pdf_id):
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM pdf_metadata WHERE pdf_id = ?", (pdf_id,))
            return conn.total_changes > 0

    def check_duplicate(self, pdf_hash):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT pdf_id FROM pdf_metadata WHERE pdf_hash = ?",
                (pdf_hash,),
            ).fetchone()
            return row["pdf_id"] if row else None

    def get_stats(self):
        with self._connect() as conn:
            pdf_count = conn.execute("SELECT COUNT(*) AS count FROM pdf_metadata").fetchone()["count"]
            chunk_count = conn.execute("SELECT COUNT(*) AS count FROM pdf_chunks").fetchone()["count"]
            size_row = conn.execute(
                "SELECT COALESCE(SUM(file_size), 0) AS total_size FROM pdf_metadata"
            ).fetchone()
            total_size = size_row["total_size"] if size_row else 0

        return {
            "total_pdfs": pdf_count,
            "total_chunks": chunk_count,
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
        }
