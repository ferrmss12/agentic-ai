import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
# requests package to fetch HTML
# BeautifulSoup function to read and structure the HTML

# Python Functions (web scraping)

def fetch_page(url: str) -> str:
    """Download a web and return a text"""
    headers = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "nl-NL,nl;q=0.9,en;q=0.8",
    }
    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
    except Exception as e:
        return f"ERROR downloading {url}: {e}"
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:6000] # Limited for small mdoels

def search_web(query: str) -> str:
    """Busca en internet y devuelve hasta 5 resultados con URL válida."""
    try:
        results = DDGS().text(query, region="nl-nl", max_results=10, backend="auto")
    except Exception as e:
        return f"ERROR in the search: {e}"

    # Nos quedamos solo con enlaces de verdad (que empiecen por http)
    links = [r for r in results if r["href"].startswith("http")][:5]

    if not links:
        return "No results found. Try a simpler query."
    return "\n".join(f"- {r['title'][:80]}: {r['href']}" for r in links)

# Tools (what the model reads) 
# Descriptions of the functions are really important
# Dictionary of dictionaries

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Download a web and return it as a text, use it to search through webs",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL from the web"}
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the internet and return the top results (title and URL). Use it to find the web page of a product when you don't have a URL. Use short queries in English, e.g. 'Lindt Excellence 70% price'",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search terms, e.g. 'Lindt Excellence 70% prijs'"}
                },
                "required": ["query"],
            },
        },
    },
]

# Bridging Functions and Tools

TOOL_FUNCTIONS = {"fetch_page": fetch_page, "search_web": search_web}

