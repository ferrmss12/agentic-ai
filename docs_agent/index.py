import json
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from config import client, DOCS_DIR, EMBED_MODEL

INDEX_FILE = Path(__file__).parent / "index.npz"  
CHUNK_SIZE, OVERLAP = 800, 200

def _kind(filename: str) -> str:
    """Decide the type of file by the name, instead of the LLM doing it"""
    return "cover_letter" if filename.lower().startswith("cover letter") else "paper"

def _is_references(text: str) -> bool:
    """A page containing lots of years is likely to be a reference"""
    years = re.findall(r"\b(19|20)\d{2}\b", text)
    return len(years) > 15

def _chunks(text: str) -> list:
    """800 characters chunks with 200 overlap, ignoring newlines"""
    text = " ".join(text.split())
    step = CHUNK_SIZE - OVERLAP
    return [text[i:i + CHUNK_SIZE] for i in range(0, max(len(text) - OVERLAP, 1), step)]


def _embed(texts: list) -> np.ndarray:
    """Normalized embeddings for a list of texts, batching 32 at a time"""
    vecs = []
    for i in range(0, len(texts), 32):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 32])
        vecs += [d.embedding for d in resp.data]
    v = np.array(vecs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def build_index():
    meta, texts = [], []
    for f in sorted(Path(DOCS_DIR).glob("*.pdf")):
        for i, page in enumerate(PdfReader(f).pages, start=1):
            text = page.extract_text() or ""
            if _is_references(text):
                continue
            for chunk in _chunks(text):
                if len(chunk) < 100:  # Small chunks are likely to be noise
                    continue
                meta.append({"file": f.name, "page": i, "kind": _kind(f.name), "text": chunk})
                texts.append("search_document: " + chunk)
    print(f"Embedding {len(texts)} chunks... (only the first time)")
    vectors = _embed(texts)
    np.savez(INDEX_FILE, vectors=vectors, meta=np.array(json.dumps(meta)))
    return vectors, meta


_INDEX = None

def load_index():
    """Load the index from disk, or build it if it does not exist yet. Returns (vectors, meta)"""
    global _INDEX
    if _INDEX is None:
        if INDEX_FILE.exists():
            data = np.load(INDEX_FILE)
            _INDEX = (data["vectors"], json.loads(str(data["meta"])))
        else:
            _INDEX = build_index()
    return _INDEX


def semantic_search(query: str, kind: str = "paper") -> str:
    """Search by meaning: the 5 chunks most similar to the query."""
    vectors, meta = load_index()
    q = _embed(["search_query: " + query])[0]
    scores = vectors @ q  # dot product = cosine similarity (they are normalized)
    hits, seen_pages = [], set()
    for idx in np.argsort(-scores):
        m = meta[idx]
        if kind not in ("all", m["kind"]):
            continue
        if (m["file"], m["page"]) in seen_pages:   # 👈 ya tenemos un trozo de esta página
            continue
        if len(re.findall(r"\b(19|20)\d{2}\b", m["text"])) >= 3:
            continue
        seen_pages.add((m["file"], m["page"]))
        hits.append(f"[{m['file']}, p.{m['page']}] (sim {scores[idx]:.2f}) ...{m['text']}...")
        if len(hits) == 5:
            break
    return "\n\n".join(hits) or "No matches."