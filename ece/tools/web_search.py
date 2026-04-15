"""
Web Search tool – Layer 3 verification.

Priority:
  1. duckduckgo-search library (pip install duckduckgo-search)
  2. DuckDuckGo Instant Answer JSON API (no library, no key required)
"""
import json
import logging
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

_DDG_INSTANT = "https://api.duckduckgo.com/"
_TIMEOUT = 10


def search(query: str, max_results: int = 5) -> list[dict]:
    """
    Return up to *max_results* results as list of
    ``{"title": str, "url": str, "snippet": str}``.
    Returns [] on any failure.
    """
    try:
        return _ddgs_search(query, max_results)
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("duckduckgo-search failed (%s), falling back", exc)

    return _instant_search(query, max_results)


# ── Backend 1: duckduckgo-search library ────────────────────────────────────

def _ddgs_search(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS  # type: ignore  (new package name)
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore  (old package name)
    with DDGS() as ddgs:
        hits = ddgs.text(query, max_results=max_results)
    return [
        {"title": h["title"], "url": h["href"], "snippet": h["body"]}
        for h in (hits or [])
    ]


# ── Backend 2: DuckDuckGo Instant Answer API ────────────────────────────────

def _instant_search(query: str, max_results: int) -> list[dict]:
    params = urllib.parse.urlencode({
        "q": query, "format": "json", "no_html": "1", "skip_disambig": "1",
    })
    req = urllib.request.Request(
        f"{_DDG_INSTANT}?{params}",
        headers={"User-Agent": "ECE/0.1 (research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            data = json.loads(resp.read())
    except Exception as exc:
        logger.warning("Instant answer API failed: %s", exc)
        return []

    results: list[dict] = []

    # Abstract (single best answer)
    if data.get("AbstractText"):
        results.append({
            "title": data.get("Heading", "DuckDuckGo Abstract"),
            "url": data.get("AbstractURL", ""),
            "snippet": data["AbstractText"][:400],
        })

    # Related topics
    for topic in data.get("RelatedTopics", [])[:max_results - len(results)]:
        if isinstance(topic, dict) and topic.get("Text"):
            results.append({
                "title": topic.get("Text", "")[:80],
                "url": topic.get("FirstURL", ""),
                "snippet": topic.get("Text", "")[:400],
            })

    return results[:max_results]
