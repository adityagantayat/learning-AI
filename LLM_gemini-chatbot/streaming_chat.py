"""Task 3: Multi-turn streaming CLI chatbot."""

from google.genai import errors, types

from config import MODEL, client

SYSTEM_INSTRUCTION = """
You are a senior Python developer.
Always explain concepts with practical examples.
Never provide code without explaining how it works.
"""

try:
    chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
    )

    print("Chatbot ready! Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        print("\nBot: ", end="", flush=True)
        for chunk in chat.send_message_stream(user_input):
            if chunk.text:
                print(chunk.text, end="", flush=True)
        print("\n")
except errors.APIError as e:
    print(f"\nAPI error ({e.code}): {e.message}\n")
