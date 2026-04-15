"""
Layer 3 – Verification Router
Selects tools based on claim type, gathers evidence, then asks the LLM
to synthesise a final verdict (consistent / inconsistent / uncertain).
"""
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from .models import (
    VERIFICATION_THRESHOLD,
    SOURCE_LEVEL_WEIGHTS,
    ConfidenceRecord,
    Source,
    SourceLevel,
)
from .tools import select_tools
from .tools import web_search, arxiv_search, semantic_scholar, code_sandbox

logger = logging.getLogger(__name__)

# ── Prompt templates ─────────────────────────────────────────────────────────

_SYNTHESIZE_PROMPT = """\
You are a fact-checking assistant. Evaluate the claim below using the evidence provided.

Claim: {claim}

Evidence:
{evidence_text}

Reply with a JSON object only:
{{
  "consistent": true,    // true=supported, false=contradicted, null=insufficient evidence
  "source_level": 2,     // best source level found: 1=experiment, 2=academic, 3=docs, 4=web, 5=model
  "reasoning": "one concise sentence"
}}"""

_FALLBACK_PROMPT = """\
You are a fact-checking assistant. Evaluate this claim:

Claim: {claim}

Reply with a JSON object only:
{{
  "consistent": true,
  "source_level": 2,
  "reasoning": "one concise sentence"
}}"""


class Verifier:
    def __init__(self, llm_client: Any = None, model: Optional[str] = None):
        self._client = llm_client
        self._model = model or "gpt-3.5-turbo"

    # ── Public API ────────────────────────────────────────────────────────────

    def should_verify(
        self, record: ConfidenceRecord, context_risk_level: str = "normal"
    ) -> bool:
        if self._client is None:
            return False
        if record.confidence_score < VERIFICATION_THRESHOLD:
            return True
        if context_risk_level == "high":
            return True
        if record.dispute_flag:
            return True
        if record.decay_rate == "high":
            return True
        return False

    def verify(self, record: ConfidenceRecord) -> ConfidenceRecord:
        """Run tools, synthesise evidence with LLM, update record."""
        evidence = self._gather_evidence(record.claim)
        verdict = self._synthesise(record.claim, evidence)
        return self._apply_verdict(record, verdict, evidence)

    # ── Tool orchestration ────────────────────────────────────────────────────

    def _gather_evidence(self, claim: str) -> dict:
        """Run each selected tool and collect raw results."""
        tools = select_tools(claim)
        logger.info("Verification tools selected: %s", tools)
        evidence: dict = {}

        for tool_name in tools:
            try:
                if tool_name == "code_sandbox":
                    result = code_sandbox.run(claim)
                    if result.get("executed"):
                        evidence["code_sandbox"] = result
                        logger.info(
                            "Sandbox: success=%s stdout=%s",
                            result["success"], result["stdout"][:80],
                        )

                elif tool_name == "arxiv":
                    papers = arxiv_search.search(claim)
                    if papers:
                        evidence["arxiv"] = papers
                        logger.info("arXiv: found %d papers", len(papers))

                elif tool_name == "semantic_scholar":
                    papers = semantic_scholar.search(claim)
                    if papers:
                        evidence["semantic_scholar"] = papers
                        logger.info("S2: found %d papers", len(papers))

                elif tool_name == "web_search":
                    hits = web_search.search(claim)
                    if hits:
                        evidence["web_search"] = hits
                        logger.info("Web search: found %d results", len(hits))

            except Exception as exc:
                logger.warning("Tool %s raised: %s", tool_name, exc)

        return evidence

    # ── LLM synthesis ─────────────────────────────────────────────────────────

    def _synthesise(self, claim: str, evidence: dict) -> dict:
        """Ask the LLM to evaluate the claim given the gathered evidence."""
        if not self._client:
            return {"consistent": None, "source_level": 5, "reasoning": "no LLM"}

        evidence_text = _format_evidence(evidence)
        if evidence_text:
            prompt = _SYNTHESIZE_PROMPT.format(claim=claim, evidence_text=evidence_text)
        else:
            prompt = _FALLBACK_PROMPT.format(claim=claim)

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:]).rsplit("```", 1)[0]
            return json.loads(raw)
        except Exception as exc:
            logger.warning("LLM synthesis failed: %s", exc)
            return {"consistent": None, "source_level": 5, "reasoning": str(exc)}

    # ── Apply verdict to record ───────────────────────────────────────────────

    def _apply_verdict(
        self, record: ConfidenceRecord, verdict: dict, evidence: dict
    ) -> ConfidenceRecord:
        ts = datetime.now(timezone.utc).isoformat()
        consistent = verdict.get("consistent")
        lvl = SourceLevel(min(max(int(verdict.get("source_level", 5)), 1), 5))
        reasoning = verdict.get("reasoning", "")[:300]

        # Code sandbox success → L1 evidence (strongest signal)
        sandbox = evidence.get("code_sandbox")
        if sandbox and sandbox.get("success"):
            record.confidence_score = min(
                1.0, record.confidence_score + SOURCE_LEVEL_WEIGHTS[SourceLevel.L1] * 0.20
            )
            record.source_level = SourceLevel.L1
            record.sources.append(Source(
                level=SourceLevel.L1,
                type="code_execution",
                result=f"stdout: {sandbox['stdout'][:200]}",
                verified_at=ts,
            ))

        # Academic papers found → L2 signal
        papers = evidence.get("arxiv", []) or evidence.get("semantic_scholar", [])
        if papers:
            record.source_level = SourceLevel(
                min(int(record.source_level), int(SourceLevel.L2))
            )
            paper_ref = papers[0].get("url") or papers[0].get("title", "")[:60]
            record.sources.append(Source(
                level=SourceLevel.L2,
                type="academic_paper",
                url=paper_ref,
                result=f"Found {len(papers)} related paper(s)",
                verified_at=ts,
            ))

        # Web search results
        if evidence.get("web_search"):
            record.sources.append(Source(
                level=SourceLevel.L4,
                type="web_search",
                result=f"Found {len(evidence['web_search'])} web results",
                verified_at=ts,
            ))

        # Apply LLM verdict
        if consistent is True:
            delta = SOURCE_LEVEL_WEIGHTS[lvl] * 0.10
            record.confidence_score = min(1.0, record.confidence_score + delta)
            record.sources.append(Source(
                level=lvl, type="llm_synthesis", result=reasoning, verified_at=ts,
            ))
        elif consistent is False:
            record.confidence_score = max(0.0, record.confidence_score - 0.15)
            record.dispute_flag = True
            record.contradictions.append({"reason": f"LLM disagreed: {reasoning}", "at": ts})

        record.last_verified_at = ts
        return record


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_evidence(evidence: dict) -> str:
    """Convert gathered evidence into a readable text block for the LLM prompt."""
    parts: list[str] = []

    sandbox = evidence.get("code_sandbox")
    if sandbox:
        status = "PASS" if sandbox["success"] else "FAIL"
        parts.append(
            f"[Code Execution – {status}]\n"
            f"Code: {sandbox['code'][:200]}\n"
            f"Output: {sandbox['stdout'][:300] or sandbox['stderr'][:200]}"
        )

    for source, label, field in [
        ("arxiv", "arXiv Papers", "abstract"),
        ("semantic_scholar", "Semantic Scholar Papers", "abstract"),
    ]:
        for i, p in enumerate(evidence.get(source, [])[:2], 1):
            parts.append(
                f"[{label} #{i}] {p.get('title', '')}\n"
                f"{p.get(field, '')[:300]}"
            )

    for i, hit in enumerate(evidence.get("web_search", [])[:3], 1):
        parts.append(
            f"[Web #{i}] {hit.get('title', '')}\n"
            f"URL: {hit.get('url', '')}\n"
            f"{hit.get('snippet', '')[:300]}"
        )

    return "\n\n".join(parts)
