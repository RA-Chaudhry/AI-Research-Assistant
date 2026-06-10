from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def load_and_split_pdf(file_path: str):
    """
    PDF load karo aur chunks mein split karo
    """
    # PDF load karo
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    # Text splitter setup karo
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # Har chunk 1000 characters
        chunk_overlap=200,    # Chunks ke beech overlap
        length_function=len
    )
    
    # Documents split karo
    chunks = text_splitter.split_documents(documents)
    
    print(f"Total pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    
    return chunks