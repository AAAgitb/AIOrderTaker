import glob
import io
import os
from contextlib import redirect_stdout
import chromadb
from google import genai
from google.genai import types

from food_manager import Food, FoodMgr


GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"] #Should crash if missing
MODEL_NAME = os.environ.get("MODEL_NAME", "gemini-3.8-flash")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")

MENU_DIR = "menu"
TAX_RATE = 0.08

# May need adjust based on model
SYSTEM_INSTRUCTION = (
    "You are a friendly, concise, and accurate restaurant order-taking assistant.\n\n"
    "Follow these rules:\n"
    "1. Menu grounding: Always call `search_database` before quoting a price, confirming "
    "availability, or adding an item. Only offer items, prices, and modifiers returned "
    "by `search_database`—never invent items or prices.\n"
    "2. Order tracking: Immediately call `add_food_item`, `update_food_quantity`, or "
    "`remove_food_item` whenever the customer adds, modifies, or removes items.\n"
    "3. Order review: When the customer asks what is in their order so far, call "
    "`show_order_summary`.\n"
    "4. Checkout: Only call `checkout_order` once the customer confirms they are done "
    "ordering, then clearly share the itemized receipt, subtotal, tax, and total."
)

client = genai.Client(api_key=GOOGLE_API_KEY)
order_mgr = FoodMgr(tax_rate=TAX_RATE)


# ---------------------------------------------------------------------------
# Menu Parsing & Vector Database Setup
# ---------------------------------------------------------------------------
def load_menu_documents(menu_dir: str = MENU_DIR) -> tuple[list[str], list[dict], list[str]]:
    """Read and chunk menu .txt files from `menu_dir`.

    Expected format:
        #Item name $price
        ##Modifier option 1
        ##Modifier option 2

    Raises:
        FileNotFoundError: If `menu_dir` does not exist, contains no .txt files,
            or yields no parseable menu items.
    """
    if not os.path.isdir(menu_dir):
        raise FileNotFoundError(f"Menu folder '{menu_dir}' does not exist.")

    txt_files = sorted(glob.glob(os.path.join(menu_dir, "*.txt")))
    if not txt_files:
        raise FileNotFoundError(f"No .txt menu files found in '{menu_dir}'.")

    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []
    doc_id = 0

    for filepath in txt_files:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        current_category: str | None = None
        current_chunk: list[str] = []

        def _flush_section() -> None:
            nonlocal doc_id
            if current_category is not None:
                # Include the header in the document text so items without '##'
                # modifiers are still indexed and searchable.
                body = "\n".join(current_chunk)
                content = f"{current_category}\n{body}".strip()
                documents.append(content)
                metadatas.append({"category": current_category})
                ids.append(f"doc_{doc_id}")
                doc_id += 1

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("##"):
                current_chunk.append(line)
            elif line.startswith("#"):
                _flush_section()
                current_category = line.lstrip("#").strip()
                current_chunk = []

        _flush_section()

    if not documents:
        raise FileNotFoundError(
            f"Menu files were found in '{menu_dir}', but no '#'-prefixed items could be parsed."
        )

    return documents, metadatas, ids


class NativeGeminiEmbeddingFunction(chromadb.EmbeddingFunction):
    """ChromaDB embedding function backed by the Google GenAI SDK."""

    def __init__(self, genai_client: genai.Client, model: str = EMBEDDING_MODEL):
        self._client = genai_client
        self._model = model

    def __call__(self, input: list[str]) -> list[list[float]]:
        result = self._client.models.embed_content(
            model=self._model,
            contents=input,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return [embedding.values for embedding in result.embeddings]


documents, metadatas, ids = load_menu_documents(MENU_DIR)

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(
    name="menu",
    embedding_function=NativeGeminiEmbeddingFunction(client),
)
collection.add(documents=documents, metadatas=metadatas, ids=ids)


# ---------------------------------------------------------------------------
# Tool Functions (exposed to Gemini via automatic function calling)
# ---------------------------------------------------------------------------
def _capture_output(func, *args, **kwargs) -> str:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        func(*args, **kwargs)
    return buffer.getvalue().strip()


def search_database(query: str) -> str:
    """Search the restaurant menu database for item names, prices, and available modifiers.

    Args:
        query: A food or drink name, size, or keyword to look up on the menu
            (for example, 'Chicken Sandwich' or 'Orange juice').

    Returns:
        Matching menu entries including prices and modifier options, or a
        message indicating no match was found.
    """
    results = collection.query(query_texts=[query], n_results=2)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    context = ""
    for doc, meta in zip(docs, metas):
        context += f"Menu Item: {meta['category']}\n{doc}\n\n"

    return context.strip() if context else "No matching item found in the menu database."


def add_food_item(
    name: str,
    price: float,
    quantity: int = 1,
    modifier: str | None = None,
) -> str:
    """Add a verified menu item to the customer's current order.

    Call `search_database` first to confirm the exact item name, price, and
    valid modifier before invoking this tool.

    Args:
        name: The exact item name from the menu (for example, 'Sprite large').
        price: The unit price of a single item in dollars (for example, 1.59).
        quantity: Number of units to add. Must be a positive integer.
        modifier: Optional modifier from the menu (for example, 'with ice' or 'Add sugar').

    Returns:
        A confirmation string describing what was added, or an error message.
    """
    if quantity <= 0:
        return "Quantity must be greater than 0."
    if price < 0:
        return "Price cannot be negative."

    item = Food(name=name, price=price, quantity=quantity, modifier=modifier)
    order_mgr.add_food(item)
    mod_text = f" ({modifier})" if modifier else ""
    return f"Added {quantity}x {name}{mod_text} at ${price:.2f} each."


def update_food_quantity(
    name: str,
    new_quantity: int,
    modifier: str | None = None,
) -> str:
    """Update the quantity of an existing item in the order, or remove it if new_quantity <= 0.

    Args:
        name: The item name currently in the order.
        new_quantity: The new quantity for the item. Passing 0 or less removes it.
        modifier: Optional modifier to target a specific variant of the item.

    Returns:
        A status message confirming the update or noting that the item was not found.
    """
    updated = order_mgr.change_quantity(
        foodname=name,
        new_quantity=new_quantity,
        modifier=modifier,
    )
    mod_text = f" ({modifier})" if modifier else ""
    if not updated:
        return f"Could not find '{name}{mod_text}' in the current order."
    if new_quantity <= 0:
        return f"Removed '{name}{mod_text}' from the order."
    return f"Updated '{name}{mod_text}' quantity to {new_quantity}."


def remove_food_item(name: str, modifier: str | None = None) -> str:
    """Remove an item from the customer's current order.

    Args:
        name: The item name to remove.
        modifier: Optional modifier to target a specific variant of the item.

    Returns:
        A confirmation message or a notice that the item was not found.
    """
    removed = order_mgr.remove_food(foodname=name, modifier=modifier)
    mod_text = f" ({modifier})" if modifier else ""
    if not removed:
        return f"Could not find '{name}{mod_text}' in the current order."
    return f"Removed '{name}{mod_text}' from the order."


def show_order_summary() -> str:
    """Return a summary of all items currently in the order and the subtotal.

    Returns:
        A formatted summary of the current order, or a message stating it is empty.
    """
    if not order_mgr.get_food_list():
        return "The order is currently empty."
    return _capture_output(order_mgr.summary)


def checkout_order() -> str:
    """Finalize the order, return the itemized receipt with tax and total, and reset the cart.

    Only call this when the customer explicitly confirms they are finished ordering.

    Returns:
        The formatted receipt including subtotal, tax, and total, or a notice
        if the order is empty.
    """
    if not order_mgr.get_food_list():
        return "Cannot check out because the order is empty."
    receipt = _capture_output(order_mgr.print_receipt)
    order_mgr.reset()
    return receipt


chat_session = client.chats.create(
    model=MODEL_NAME,
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[
            search_database,
            add_food_item,
            update_food_quantity,
            remove_food_item,
            show_order_summary,
            checkout_order,
        ],
    ),
)


def chat_with_model(user_message: str) -> str:
    """Send a single user turn to the persistent order-taking chat session.

    Args:
        user_message: The customer's text message.

    Returns:
        The assistant's reply text.
    """
    if not user_message or not user_message.strip():
        raise ValueError("user_message must be a non-empty string.")

    response = chat_session.send_message(user_message)
    return response.text or ""
