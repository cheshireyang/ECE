"""
arXiv Search tool – Layer 3 verification (academic papers, L2 source).
Uses the official arXiv Atom API, no API key required.
"""
import logging
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)

_BASE = "http://export.arxiv.org/api/query"
_NS = {"atom": "http://www.w3.org/2005/Atom"}
_TIMEOUT = 12


def search(query: str, max_results: int = 3) -> list[dict]:
    """
    Search arXiv and return up to *max_results* papers as
    ``{"title": str, "abstract": str, "url": str, "authors": str}``.
    Returns [] on failure.
    """
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "max_results": max_results,
        "sortBy": "relevance",
    })
    url = f"{_BASE}?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ECE/0.1"})
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            xml_bytes = resp.read()
    except Exception as exc:
        logger.warning("arXiv request failed: %s", exc)
        return []

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        logger.warning("arXiv XML parse error: %s", exc)
        return []

    papers = []
    for entry in root.findall("atom:entry", _NS):
        title_el = entry.find("atom:title", _NS)
        summary_el = entry.find("atom:summary", _NS)
        id_el = entry.find("atom:id", _NS)
        authors = [
            a.find("atom:name", _NS).text
            for a in entry.findall("atom:author", _NS)
            if a.find("atom:name", _NS) is not None
        ]
        papers.append({
            "title": (title_el.text or "").strip() if title_el is not None else "",
            "abstract": (summary_el.text or "").strip()[:500] if summary_el is not None else "",
            "url": (id_el.text or "").strip() if id_el is not None else "",
            "authors": ", ".join(authors[:3]),
        })
    return papers
