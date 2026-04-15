"""
Layer 1 – Source Classifier
Auto-tags incoming information with a Source Level (L1–L5).
"""
import re
from datetime import datetime, timezone

from .models import Source, SourceLevel

# --- Patterns for each level -----------------------------------------------

_CODE_EXEC_MARKERS = (
    ">>> ", "$ python", "traceback", "stdout:", "stderr:",
    "exit code", "-> ", "result:", "output:",
)

_DOI_RE = re.compile(r"\b10\.\d{4,}/\S+")
_ARXIV_RE = re.compile(r"arxiv[:\s]\d{4}\.\d{4,}", re.IGNORECASE)

_ISBN_RE = re.compile(r"\bISBN[:\s-]?\d[\d -]{9,17}\d\b", re.IGNORECASE)

_OFFICIAL_DOC_RE = re.compile(
    r"(?:docs\.|developer\.|api\.|spec\.|reference\.|peps\.)"
    r"\w+\.\w+",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://\S+")


class SourceClassifier:
    def classify(
        self, text: str, context_type: str | None = None
    ) -> tuple[SourceLevel, Source]:
        """
        Classify text and return (SourceLevel, Source).

        *context_type* is an optional hint from the caller:
          - "code_execution" → force L1
          - "api_call"       → force L1
        """
        ts = datetime.now(timezone.utc).isoformat()

        # ── L1: Practical verification ──────────────────────────────────────
        if context_type in ("code_execution", "api_call"):
            return SourceLevel.L1, Source(
                level=SourceLevel.L1,
                type=context_type,
                result=text[:300],
                verified_at=ts,
            )

        lowered = text.lower()
        if any(m in lowered for m in _CODE_EXEC_MARKERS):
            return SourceLevel.L1, Source(
                level=SourceLevel.L1,
                type="code_execution",
                result=text[:300],
                verified_at=ts,
            )

        # ── L2: Academic paper (DOI / arXiv) ────────────────────────────────
        doi_m = _DOI_RE.search(text)
        arxiv_m = _ARXIV_RE.search(text)
        if doi_m or arxiv_m:
            url = f"https://doi.org/{doi_m.group()}" if doi_m else None
            return SourceLevel.L2, Source(
                level=SourceLevel.L2,
                url=url,
                type="academic_paper",
                verified_at=ts,
            )

        # ── L3: Book (ISBN) or official documentation ────────────────────────
        url_m = _URL_RE.search(text)
        url = url_m.group() if url_m else None

        if _ISBN_RE.search(text):
            return SourceLevel.L3, Source(
                level=SourceLevel.L3,
                type="book",
                verified_at=ts,
            )

        if url and _OFFICIAL_DOC_RE.search(url):
            return SourceLevel.L3, Source(
                level=SourceLevel.L3,
                url=url,
                type="official_doc",
                verified_at=ts,
            )

        # ── L4: Any other URL ────────────────────────────────────────────────
        if url:
            return SourceLevel.L4, Source(
                level=SourceLevel.L4,
                url=url,
                verified_at=ts,
            )

        # ── L5: No external reference → model parameters ────────────────────
        return SourceLevel.L5, Source(
            level=SourceLevel.L5,
            type="model_parameters",
            verified_at=ts,
        )
