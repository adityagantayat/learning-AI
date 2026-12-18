import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma 

from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    """Load all text files from docs folder"""
    print(f"Loading documents from {docs_path}")
    if not os.path.exists(docs_path):
        raise FileNotFoundError("No documents found")
    loader = DirectoryLoader(path=docs_path,glob="*.txt",loader_cls=TextLoader)
    documents = loader.load()
    if len(documents) == 0:
        raise ValueError("No documents found")
    for i, doc in enumerate(documents):
        print(f"\n Document {i+1}")
        print(f"\n Content Length: {len(doc.page_content)}")
        print(f"\n Content Preview: {doc.page_content[:50]}")
        print(f"\n metadata: {doc.metadata}")
    return documents

def split_documents(documents, chunk_size=800):
    """Split documents into chunks"""
    print(f"\n Splitting documents into chunks")
    text_splitter = CharacterTextSplitter(separator="\n", chunk_size=chunk_size)
    chunks = text_splitter.split_documents(documents)
    return chunks
    
def create_vector_store(chunks, vector_directory="db/chroma_db"):
    print("Cteating embeddings and storing in ChromaDB")
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )
    print("Creating ChromaDB vector store")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=vector_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print(f"Vector store created at {vector_directory}")
    return vector_store

def main():
    print("ingesting documents")
    if not os.path.exists("db/chroma_db"):
        documents = load_documents(docs_path="docs")
        chunks = split_documents(documents)
        vector_store = create_vector_store(chunks)
        print("Ingestion pipeline completed")
    else:
        print("Vector store already exists")
        


if __name__ == "__main__":
    main()
