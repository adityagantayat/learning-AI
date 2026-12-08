# %%
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from typing import Literal
from pydantic import BaseModel
load_dotenv()

client = genai.Client()


# %%
'''
a basic chatbot that would remember convesation history
'''
try:
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction="""You are a senior Python developer.
Always explain concepts with practical examples.
Never provide code without explaining how it works."""
        ),
    )

    print("Chatbot ready! Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()

        # Skip empty inputs
        if not user_input:
            continue

        # Exit condition
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Sends your message AND automatically appends both your prompt
        # and the model's reply to the chat history
        # response = chat.send_message(user_input)
        # print(f"\nBot: {response.text}\n")
        print("\nBot: ", end="", flush=True)

        for chunk in chat.send_message_stream(user_input):
            if chunk.text:
                print(chunk.text, end="", flush=True)

        print("\n")
    print(chat.get_history())
except errors.APIError as e:
    print(f"\nAPI error ({e.code}): {e.message}\n")
# %%
'''
Use the user_query variable, and modify the StructuredOP class
based on that , extract and make the query more understandable and suitable for querying the DB
'''
class StructuredOP(BaseModel):
    intent: Literal["search", "compare", "recommend", "purchase"]

    category: str | None = None
    product_type: str | None = None
    color: str | None = None
    max_price: int | None = None
    use_case: str | None = None

    sort_by: Literal["price", "rating"] | None = None
    sort_order: Literal["asc", "desc"] | None = None

user_query = "I want to buy the cheapest backpack available"
try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"{user_query} \n Extract the details from this query in the required format?",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=StructuredOP,
            system_instruction="""
        You are a product search query parser.

        Extract the user's product search intent and filters.

        Rules:
        - Do not invent missing information.
        - Use null for unspecified optional fields.
        - A request to find or identify products is a search.
        - Do not classify purchase intent merely because
          the user says they want to buy something.
        - Interpret cheapest as sorting by price ascending.
        - Interpret most expensive as sorting by price descending.
    """
        ),
    )

    print(response.text)
except errors.APIError as e:
    print(f"API error ({e.code}): {e.message}\n")


# %%
