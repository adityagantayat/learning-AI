from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from config import CHROMA_DB_DIR, MODEL
load_dotenv()

persistent_directory = CHROMA_DB_DIR

embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

db = Chroma(persist_directory=persistent_directory,
embedding_function=embedding_model,
collection_metadata={"hnsw:space":"cosine"})

query = "Did Root play in the IPL?"

retriever = db.as_retriever(search_kwargs={"k": 3})

relevant_docs = retriever.invoke(query)

# for i, doc in enumerate(relevant_docs):
#     print(f"Document {i+1}: {doc.metadata['source']}\n")   
#     print(doc.page_content)

combined_input_for_LLM = f""" Based on the following documents, please answer this question: {query}
DOCUMENTS: {chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Please provide a clear and insightful answer using only the information available in the documents that are provided, if you cant find the answer in the documents, just say that you couldn't find the answer based on the documents available
"""

messages = [
    SystemMessage(
        content=(
            "You are a helpful assistant that provides "
            "clear, concise, and insightful answers to questions "
            "based on the information provided in the documents. "
            "Always stay in character as a helpful assistant"
        )
    ),
    HumanMessage(content=combined_input_for_LLM),
]
model = ChatGoogleGenerativeAI(model=MODEL)
result = model.invoke(messages)

print("\n ---GENERATED RESPONSE---")
print("content only: \n")
print(result.content)

