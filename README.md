# Agentic AI from scratch
 
Two LLM agents built from scratch (no agent frameworks) to understand how tool-using agents work, and how they fail. Both run fully locally with [Ollama](https://ollama.com) through its OpenAI-compatible API.
 
## 1. `track_agent/`: web agent
Finds the price of a product online without being given a URL.
 
- **Tools:** `search_web` (DuckDuckGo) and `fetch_page` (requests + BeautifulSoup)
- **Loop:** the model decides which tool to call; the code executes it and returns the result, until the model stops or `MAX_STEPS` is reached
- **Guardrail:** answers are blocked if no page was actually fetched, and the source URL is added by the code, not by the model
 
## 2. `docs_agent/`: retrieval-augmented (RAG) agent over scientific papers
Answers questions about a folder of PDFs, with page-level citations `[file, p.X]`.
 
- **Tools:** `list_documents`, `search_documents`, `read_page`
- **Document typing in code:** papers and cover letters are separated by file name, so the model only chooses *what* to read
- **Retrieval, two versions compared:**
  - keyword search with TF-IDF and log-scaled term frequency (BM25-style), skipping reference pages
  - semantic search: pages split into overlapping chunks, embedded with `nomic-embed-text`, ranked by cosine similarity (index cached to disk)
- **Guardrails in code:** no answer without retrieved evidence, no empty answers, loop detection for repeated identical calls, and at least two searches with different phrasings
 
## What I learned
- **Failures were more instructive than successes:** confident answers with plausible citations that were partly wrong, repeated identical searches, ignored instructions, and examples from the prompt leaking into answers.
- **Asking in the prompt is not enough:** important behaviour has to be enforced and verified in code.
- **The bottleneck moves:** switching from Llama 3.2 (3B) to Qwen 2.5 (7B) fixed most reasoning failures, after which tool quality (blocked websites, keyword retrieval missing paraphrased content) became the limiting factor.
- **Debug what the model receives, not what you print:** a missing tool result was found by tracking prompt tokens per step.
 
## Structure (both agents)
```
config.py   # model, endpoint, system prompt
tools.py    # tool functions + tool schemas (TOOLS) + name→function map (TOOL_FUNCTIONS)
agent.py    # the agent loop and guardrails
main.py     # entry point
index.py    # (docs_agent) chunking, embeddings and semantic search
```
 
## Run
```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text      # docs_agent only
pip install openai requests beautifulsoup4 ddgs pypdf numpy
python main.py
```
 
