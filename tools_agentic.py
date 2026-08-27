"""
Tools for the Agentic RAG extension (matches your 'Agentic-RAG-E2E'
diagram's TOOLS stage: Web Search Tool, Source Finder Tool, Download
Tool). Self-contained so it drops into the existing step-by-step demo
without touching steps 1-5.

Same safety scoping as your earlier book-agent-rag project: the
download tool only auto-fetches from an approved open-access domain
list. For anything else (most in-copyright textbooks) it returns a
reference link instead of pretending to download it -- worth calling
out live, since it's an honest, realistic behaviour for an agent to
have.
"""
import os
from urllib.parse import urlparse

import requests

try:
    # duckduckgo_search was renamed to `ddgs` -- prefer the new package
    # if the student has installed it (`pip install ddgs`), and fall
    # back to the old one so this still runs either way.
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

DOWNLOAD_DIR = "./downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

APPROVED_DOWNLOAD_DOMAINS = [
    "archive.org",
    "openlibrary.org",
    "gutenberg.org",
    "arxiv.org",
    "greenteapress.com",  # Allen Downey's books (e.g. "Think Data Structures")
                          # are released under a Creative Commons license and
                          # hosted here as direct PDFs -- verified open-access.
]


def web_search_tool(query: str, max_results: int = 5) -> list[dict]:
    """Step 5 (Tools): Web Search Tool — search the web/repositories for the book."""
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(
                    {"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")}
                )
    except Exception as e:
        results.append({"error": str(e)})
    return results


def source_finder_tool(search_results: list[dict]) -> dict:
    """Step 5 (Tools): Source Finder Tool — identify a valid link (PDF/book source)."""
    for r in search_results:
        url = r.get("url")
        if not url:
            continue
        domain = urlparse(url).netloc.replace("www.", "")
        if any(domain.endswith(d) for d in APPROVED_DOWNLOAD_DOMAINS):
            return {
                "chosen_url": url,
                "title": r.get("title"),
                "status": "download_approved",
                "reason": f"{domain} is an approved open-access source.",
            }
    if search_results:
        top = search_results[0]
        return {
            "chosen_url": top.get("url"),
            "title": top.get("title"),
            "status": "reference_only",
            "reason": "No open-access source found; returning a reference link "
            "instead of downloading an in-copyright file.",
        }
    return {"chosen_url": None, "title": None, "status": "not_found", "reason": "No results."}


def download_tool(url: str, filename: str) -> dict:
    """Step 5 (Tools): Download Tool — download the book from the selected source."""
    domain = urlparse(url).netloc.replace("www.", "")
    if not any(domain.endswith(d) for d in APPROVED_DOWNLOAD_DOMAINS):
        return {
            "success": False,
            "message": f"Refused: '{domain}' is not an approved open-access source. "
            "Returning the link as a reference instead.",
            "reference_url": url,
        }
    path = os.path.join(DOWNLOAD_DIR, filename)
    try:
        resp = requests.get(url, timeout=30, stream=True)
        resp.raise_for_status()
        with open(path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        size_mb = round(os.path.getsize(path) / (1024 * 1024), 2)
        return {"success": True, "path": path, "size_mb": size_mb}
    except Exception as e:
        return {"success": False, "message": str(e), "reference_url": url}


# Tool schemas in the OpenAI/Ollama tool-calling format
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search_tool",
            "description": "Search the web/repositories for a book by title/author.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "source_finder_tool",
            "description": "Given search results, pick the best valid link "
            "(preferring open-access/legal sources).",
            "parameters": {
                "type": "object",
                "properties": {
                    "search_results": {"type": "array", "items": {"type": "object"}}
                },
                "required": ["search_results"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "download_tool",
            "description": "Download the book file from a chosen URL if it's an "
            "approved open-access source; otherwise returns a reference link.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "filename": {"type": "string"},
                },
                "required": ["url", "filename"],
            },
        },
    },
]

TOOL_IMPL = {
    "web_search_tool": web_search_tool,
    "source_finder_tool": source_finder_tool,
    "download_tool": download_tool,
}