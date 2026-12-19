from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from config import CHROMA_DB_DIR, MODEL
load_dotenv()

persistent_directory = CHROMA_DB_DIR

embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

db = Chroma(persist_directory=persistent_directory,
embedding_function=embedding_model,
collection_metadata={"hnsw:space":"cosine"})

model = ChatGoogleGenerativeAI(model=MODEL)

chat_history = []


def extract_text(content) -> str:
    """Normalize LangChain AIMessage content (str or content-block list) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return str(content).strip()


def ask_question(user_question):
    print(f"\n You asked: {user_question}")
    if chat_history:
        messages = [SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable in a stateless vector database. Just return the rewritten question")
        ] + chat_history + [HumanMessage(content=f"New Question: {user_question}")]

        result = model.invoke(messages)
        search_question = extract_text(result.content)
        print(f"Search Query: {search_question}")
    else:
        search_question = user_question
        print(f"Search Query: {search_question}")

    retriever = db.as_retriever(search_kwargs={"k":3})
    docs = retriever.invoke(search_question)
    combined_input_for_LLM = f""" Based on the following documents, please answer this question: {user_question}
                            DOCUMENTS: {chr(10).join([f"- {doc.page_content}" for doc in docs])}

                            Please provide a clear and insightful answer using only the information available in the documents that are provided, if you cant find the answer in the documents, just say that you couldn't find the answer based on the documents available
                            """    
    messages = [
        SystemMessage(content="You are a helpful assistant that answers question only based on the provided documents and the conversation history")
    ] + chat_history + [HumanMessage(content=combined_input_for_LLM)]
    result = model.invoke(messages)
    answer = extract_text(result.content)
    print(f"\n Answer: {answer}")
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))
    return answer
def start_chat():
    print("Starting Chat with History-Aware RAG")
    print("Type 'exit' to quit")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "exit":
            print("Goodbye!!!")
            break
        ask_question(user_input)

if __name__ == "__main__":
    start_chat()