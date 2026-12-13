from openai import OpenAI

# Model path
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# Model
MODEL = "qwen2.5:7b"

SYSTEM_PROMPT = """You are a price-tracking agent. Follow these steps:
1. If you don't have a URL, use search_web with a SHORT English query: product name + 'price'
   (e.g. 'Lindt Excellence 70% price').
2. If search_web returns no results, try again with a different, simpler query. Try up to 3 times.
3. Use fetch_page on the most relevant shop URL 
4. If the page has no price, try fetch_page on another URL from the results.
5. Only when you have the price, answer in English: product, shop, price.
Never invent a price. If you fail after trying, say so."""

TEMPERATURE = 0