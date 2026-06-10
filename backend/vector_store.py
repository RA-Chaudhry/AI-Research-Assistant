# vector_store.py
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os

# .env file se API key load karo
load_dotenv()

def get_embeddings():
    """
    Gemini embeddings setup karo
    """
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    return embeddings

def create_vector_store(chunks, persist_dir="./chroma_db"):
    """
    Chunks ko vector store mein save karo
    
    Args:
        chunks: List of Document objects
        persist_dir: Directory to persist the vector store
    
    Returns:
        Chroma vector store object
    """
    embeddings = get_embeddings()
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    
    print(f"✅ Vector store successfully created at {persist_dir}!")
    print(f"📊 Total chunks indexed: {len(chunks)}")
    return vector_store

def load_vector_store(persist_dir="./chroma_db"):
    """
    Pehle se bana hua vector store load karo
    
    Args:
        persist_dir: Directory where vector store is saved
    
    Returns:
        Chroma vector store object or None if not found
    """
    if not os.path.exists(persist_dir):
        print(f"⚠️ Vector store not found at {persist_dir}")
        return None
    
    try:
        embeddings = get_embeddings()
        
        vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings
        )
        
        print(f"✅ Vector store loaded successfully from {persist_dir}!")
        return vector_store
    except Exception as e:
        print(f"❌ Error loading vector store: {e}")
        return None

def delete_vector_store(persist_dir="./chroma_db"):
    """
    Purana vector store delete karo (agar naya document upload ho raha hai)
    
    Args:
        persist_dir: Directory to delete
    """
    import shutil
    
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        print(f"🗑️ Deleted old vector store at {persist_dir}")

def get_vector_store_stats(persist_dir="./chroma_db"):
    """
    Vector store ke baare mein information do
    
    Args:
        persist_dir: Directory of vector store
    
    Returns:
        Dict with statistics
    """
    if not os.path.exists(persist_dir):
        return {"exists": False, "message": "Vector store not found"}
    
    # Count how many files in the directory
    import glob
    files = glob.glob(f"{persist_dir}/*")
    
    return {
        "exists": True,
        "location": persist_dir,
        "file_count": len(files),
        "size_mb": round(sum(os.path.getsize(f) for f in files) / (1024 * 1024), 2)
    }


# ============ INTEGRATION WITH RAG PIPELINE ============
class VectorStoreManager:
    """
    Vector store manager for RAG pipeline
    Yeh class aapke OptimizedRAG ke saath kaam karegi
    """
    
    def __init__(self, persist_dir="./chroma_db"):
        self.persist_dir = persist_dir
        self.vector_store = None
        self.embeddings = None
    
    def initialize(self):
        """Embeddings aur vector store initialize karo"""
        self.embeddings = get_embeddings()
        self.vector_store = load_vector_store(self.persist_dir)
        return self.vector_store is not None
    
    def create_from_documents(self, chunks):
        """Naya vector store create karo documents se"""
        # Purana delete karo (agar hai toh)
        delete_vector_store(self.persist_dir)
        
        # Naya banao
        self.vector_store = create_vector_store(chunks, self.persist_dir)
        return self.vector_store
    
    def similarity_search(self, query, k=4):
        """Similarity search karo"""
        if not self.vector_store:
            print("⚠️ Vector store not initialized!")
            return []
        
        docs = self.vector_store.similarity_search(query, k=k)
        return docs
    
    def get_retriever(self, k=4):
        """Retriever object do (LangChain ke saath compatibility ke liye)"""
        if not self.vector_store:
            return None
        return self.vector_store.as_retriever(search_kwargs={"k": k})


# ============ USAGE EXAMPLE ============
if __name__ == "__main__":
    # Test vector store functionality
    print("Testing Vector Store...")
    
    # Check stats
    stats = get_vector_store_stats()
    print(f"Vector Store Stats: {stats}")
    
    # Try to load
    vs = load_vector_store()
    if vs:
        print("✅ Vector store is ready to use!")
    else:
        print("⚠️ No vector store found. Create one using create_vector_store(chunks)")