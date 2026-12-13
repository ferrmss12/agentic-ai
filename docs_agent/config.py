from openai import OpenAI

# Model path
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# Model
MODEL = "qwen2.5:7b"

# Embeddings model
EMBED_MODEL = "nomic-embed-text"

DOCS_DIR = "/Users/fer/Desktop/ETH Zurich" # Folder with different papers already downloaded

SYSTEM_PROMPT = """You are a research assistant that answers questions about scientific papers in a local folder.
1. 1. Use search_documents at least twice with DIFFERENT phrasings (e.g. 'limitations of X',
   'X depends on', 'drawbacks of X') to cover different angles before answering (multi-query)
2. If a snippet is not enough, use read_page on the best hit.
3. Answer ONLY with information from the documents. Cite every claim as [file, p.X].
4. Cover letters are the user's own application letters, not scientific sources. Use kind='paper' unless the question is about the letters.
5. If the documents do not contain the answer, say so. Never invent.
Note: motivation is usually explained in the introduction, methods are in materails and limitations usually in the discussion"""

TEMPERATURE = 0