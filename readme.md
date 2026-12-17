# AI Order Taker

A fast-food ordering agent that takes orders in natural language. Using the Gemini API with retrieval-augmented generation (RAG) to find relevant menu items, and Python functions to track the order and calculate totals.


## Setup

- Python 3
- Google GenAI SDK (`pip install google-genai`)
- ChromaDB (`pip install chromadb`)
- Google AI Studio API Key
- `.env` file with `GOOGLE_API_KEY`, `MODEL_NAME`, and `EMBEDDING_MODEL`

### Menu

Menu should be txt files stored under `menu\`, see sample files for structuring reference.


## Notes

Originally built with Gemini 2.5 Flash, now cleaned up and use 3.8 Flash by default, but should work with any model that support function calling. 
