# Gemini API Examples

Three simple Python scripts demonstrating core Gemini API features with the `google-genai` SDK:

1. **`structured_output.py`** — Passes system instructions and a Pydantic model (`ProductSearchQuery`) to get validated JSON output.
2. **`function_tools.py`** — Passes Python functions (`search_products`, `get_product_details`, `check_inventory`, `reserve_product`) as tools that Gemini can call.
3. **`streaming_chat.py`** — Multi-turn CLI chatbot that remembers conversation history and streams replies.

## Folder Structure

```text
LLM_gemini-chatbot/
├── .env                  # Local API key (git-ignored)
├── README.md
├── config.py             # Loads .env and creates the shared Gemini client
├── catalog.py            # Sample product list
├── structured_output.py  # Task 1: System instructions + structured JSON
├── function_tools.py     # Task 2: Python functions as Gemini tools
└── streaming_chat.py     # Task 3: Multi-turn streaming CLI chatbot
```

## Setup

1. Install dependencies in your virtual environment:
   ```bash
   pip install google-genai pydantic python-dotenv
   ```
2. Add your API key to `LLM_gemini-chatbot/.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## How to Run

```bash
cd LLM_gemini-chatbot

python structured_output.py
python function_tools.py
python streaming_chat.py
```
