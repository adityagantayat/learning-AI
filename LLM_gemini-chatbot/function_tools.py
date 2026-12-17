"""Task 2: Passing Python functions as tools to Gemini."""

from google.genai import errors, types

from catalog import products
from config import MODEL, client


def search_products(
    max_price: int | None = None,
    category: str | None = None,
    product_type: str | None = None,
    color: str | None = None,
):
    """Search products by category, product type, color, and max price (INR).

    Results are sorted by price ascending.
    """
    matching_products = []

    for product in products:
        if max_price is not None and product["price"] > max_price:
            continue
        if category is not None and product["category"].lower() != category.lower():
            continue
        if product_type is not None and product["product_type"].lower() != product_type.lower():
            continue
        if color is not None and product["color"].lower() != color.lower():
            continue

        matching_products.append(
            {
                "product_id": product["product_id"],
                "name": product["name"],
                "price": product["price"],
                "color": product["color"],
                "product_type": product["product_type"],
                "stock": product["stock"],
            }
        )

    matching_products.sort(key=lambda p: p["price"])
    return matching_products


def get_product_details(product_id: str):
    """Return full details for a product by ID."""
    for product in products:
        if product["product_id"].lower() == product_id.lower():
            return product

    return {"error": f"Product with ID {product_id} was not found."}


def check_inventory(product_id: str):
    """Check current stock count and availability for a product ID."""
    product = get_product_details(product_id)
    if "error" in product:
        return product

    return {
        "product_id": product["product_id"],
        "stock": product["stock"],
        "in_stock": product["stock"] > 0,
    }


def reserve_product(product_id: str):
    """Reserve one unit of an in-stock product and return its updated record."""
    for product in products:
        if product["product_id"].lower() == product_id.lower():
            if product["stock"] <= 0:
                return {"error": f"Product {product['product_id']} is out of stock."}
            product["stock"] -= 1
            return product

    return {"error": f"Product with ID {product_id} was not found."}


user_query = "Find the cheapest black backpack under ₹3,000, and reserve it if available."

try:
    response = client.models.generate_content(
        model=MODEL,
        contents=user_query,
        config=types.GenerateContentConfig(
            tools=[
                search_products,
                get_product_details,
                check_inventory,
                reserve_product,
            ]
        ),
    )
    print(response.text)
except errors.APIError as e:
    print(f"API error ({e.code}): {e.message}")
