from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

persistent_directory = "db/chroma_db"

embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

db = Chroma(persist_directory=persistent_directory,
embedding_function=embedding_model,
collection_metadata={"hnsw:space":"cosine"})

query = "What is Joe Root's test 100s count?"

retriever = db.as_retriever(search_kwargs={"k": 3})

relevant_docs = retriever.invoke(query)

for i, doc in enumerate(relevant_docs):
    print(f"Document {i+1}: {doc.metadata['source']}\n")   
    print(doc.page_content)