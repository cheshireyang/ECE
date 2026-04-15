"""
Semantic Scholar Search tool – Layer 3 verification (L2 source).
Uses the public Graph API, no API key required for basic usage.
"""
import json
import logging
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"
_FIELDS = "title,abstract,year,citationCount,externalIds"
_TIMEOUT = 12


def search(query: str, max_results: int = 3) -> list[dict]:
    """
    Return up to *max_results* papers as
    ``{"title": str, "abstract": str, "year": int, "citations": int, "doi": str}``.
    Returns [] on failure.
    """
    params = urllib.parse.urlencode({
        "query": query,
        "fields": _FIELDS,
        "limit": max_results,
    })
    url = f"{_BASE}?{params}"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ECE/0.1", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            data = json.loads(resp.read())
    except Exception as exc:
        logger.warning("Semantic Scholar request failed: %s", exc)
        return []

    papers = []
    for p in data.get("data", []):
        ext = p.get("externalIds") or {}
        doi = ext.get("DOI", "")
        papers.append({
            "title": p.get("title", ""),
            "abstract": (p.get("abstract") or "")[:500],
            "year": p.get("year"),
            "citations": p.get("citationCount", 0),
            "doi": doi,
        })
    return papers
