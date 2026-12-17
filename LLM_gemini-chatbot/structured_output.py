"""Task 1: System instructions + Pydantic structured outputs."""

from typing import Literal

from google.genai import errors, types
from pydantic import BaseModel

from config import MODEL, client


class ProductSearchQuery(BaseModel):
    """Schema for the structured JSON output returned by Gemini."""

    intent: Literal["search", "compare", "recommend", "purchase"]
    category: str | None = None
    product_type: str | None = None
    color: str | None = None
    max_price: int | None = None
    use_case: str | None = None
    sort_by: Literal["price", "rating"] | None = None
    sort_order: Literal["asc", "desc"] | None = None


SYSTEM_INSTRUCTION = """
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

user_query = "I want to buy the cheapest backpack available"

try:
    response = client.models.generate_content(
        model=MODEL,
        contents=f"{user_query}\nExtract the details from this query in the required format.",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ProductSearchQuery,
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )
    print(response.text)
except errors.APIError as e:
    print(f"API error ({e.code}): {e.message}")
