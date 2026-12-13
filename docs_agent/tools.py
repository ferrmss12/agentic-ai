import re
import math
from pathlib import Path
from pypdf import PdfReader
from config import DOCS_DIR
from index import _kind, _is_references, semantic_search

_CACHE = {} # Save the already read text so there is no reprocessing

def list_documents(kind: str = "all") -> str:
    """List the documents in the folfder filtering by type"""
    lines = []
    for f in sorted(Path(DOCS_DIR).iterdir()):
        if f.name.startswith("."):  # Ignore files like .DS_Store
            continue
        k = _kind(f.name)
        if kind in ("all", k):
            pages = len(PdfReader(f).pages) if f.suffix == ".pdf" else "?"
            lines.append(f"- {f.name} ({k}, {pages} pages)")
    return "\n".join(lines) or "No documents found."

def read_page(filename: str, page: int) -> str:
    """Reads a specific pages of the PDF, starting on the first"""
    path = Path(DOCS_DIR) / filename
    if not path.exists():
        return f"ERROR: '{filename}' not found. Use list_documents to see the exact names"
    reader = PdfReader(path)
    if not 1 <= page <= len(reader.pages):
        return f"ERROR: page must be between 1 and {len(reader.pages)}."
    return (reader.pages[page - 1].extract_text() or "")[:4000]

def _load_pages(path: Path) -> list:
    if path.name not in _CACHE:
        _CACHE[path.name] = [(p.extract_text() or "") for p in PdfReader(path).pages]
    return _CACHE[path.name]

def keyword_search(query: str, kind: str = "paper") -> str:
    """Search with score TF-IDF: unique words in the query are more important, and pages with more of those words score higher. Returns the 5 best hits with citations [file, p.X]"""
    words = [w.lower() for w in query.split() if len(w) > 2]

    # 1. All pages that are candidate
    pages = []
    for f in sorted(Path(DOCS_DIR).glob("*.pdf")):
        if kind not in ("all", _kind(f.name)):
            continue
        for i, text in enumerate(_load_pages(f), start=1):
            if not _is_references(text):
                pages.append((f.name, i, text, text.lower()))

    # 2. IDF: on how many pages each word is appearing, the less the more specific that word might be
    N = len(pages)
    idf = {w: math.log(N / (1 + sum(w in low for *_, low in pages))) for w in words}

    # 3. Score each page
    hits = []
    for name, i, text, low in pages:
        score = sum(math.log1p(low.count(w)) * idf[w] for w in words)
        if score <= 0:
            continue
        present = [w for w in words if w in low]
        rarest = max(present, key=idf.get)  # Center the snippet on the most unique word
        pos = low.find(rarest)
        snippet = " ".join(text[max(0, pos - 200): pos + 300].split())
        if len(re.findall(r"\b(19|20)\d{2}\b", snippet)) >= 3:
            continue
        hits.append((score, name, i, snippet))

    if not hits:
        return "No matches. Try other keywords (synonyms or single terms)."
    hits.sort(reverse=True)
    return "\n\n".join(f"[{name}, p.{page}] ...{snip}..." for score, name, page, snip in hits[:5])

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List the available documents. Use it to see which papers or cover letters exist and their exact file names",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["paper", "cover_letter", "all"]},
                },
                "required": ["kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search inside the documents by meaning. Returns the 5 most relevant passages with citations [file, p.X]. Use a natural phrase describing what you need, e.g. 'weaknesses of CDState'",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "kind": {"type": "string", "enum": ["paper", "cover_letter", "all"]}, # enum gives the LLM a close list of options
                },
                "required": ["query", "kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Read the full text of one page of a PDF. Use it after search_documents to read the most relevant hit in detail.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Exact file name, e.g. 'Boeva - CDState - ETH.pdf'"},
                    "page": {"type": "integer", "description": "Page number, starting at 1"},
                },
                "required": ["filename", "page"],
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "list_documents": list_documents,
    "search_documents": semantic_search,
    "read_page": read_page,
}