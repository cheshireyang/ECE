"""
ECE Main Engine – orchestrates all five layers.
"""
from typing import Any, Optional

from .arbitrator import ConflictArbitrator
from .classifier import SourceClassifier
from .models import (
    SOURCE_LEVEL_LABELS,
    SOURCE_LEVEL_WEIGHTS,
    VERIFICATION_THRESHOLD,
    ConfidenceOutput,
    ConfidenceRecord,
    Dispute,
    EngineOutput,
    SourceLevel,
)
from .store import HotStore
from .verifier import Verifier


class ECEngine:
    """
    Epistemic Confidence Engine – minimal viable implementation.

    Usage::

        engine = ECEngine()
        output = engine.process("Python GIL 在 3.12 后可以被禁用",
                                 source_text="https://peps.python.org/pep-0703")
        print(output)
    """

    def __init__(
        self,
        db_path: str = "ece_hot.db",
        llm_client: Any = None,
        llm_model: Optional[str] = None,
    ):
        self._store = HotStore(db_path)
        self._classifier = SourceClassifier()
        self._arbitrator = ConflictArbitrator()
        self._verifier = Verifier(llm_client=llm_client, model=llm_model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        claim: str,
        source_text: Optional[str] = None,
        context_type: Optional[str] = None,
        context_risk_level: str = "normal",
    ) -> EngineOutput:
        """
        Process a claim through all five layers and return a structured output.

        Args:
            claim:              The knowledge claim to evaluate.
            source_text:        Text containing source evidence (URL, DOI, code output, …).
            context_type:       Optional hint: "code_execution" | "api_call".
            context_risk_level: "normal" | "high" (high forces verification).
        """
        # ── Layer 1: Source classification ──────────────────────────────────
        text_to_classify = source_text or claim
        source_level, source = self._classifier.classify(
            text_to_classify, context_type
        )
        initial_score = SOURCE_LEVEL_WEIGHTS[source_level]

        record = ConfidenceRecord(
            claim=claim,
            confidence_score=initial_score,
            source_level=source_level,
            sources=[source],
        )

        # ── Layer 2: Conflict arbitration ───────────────────────────────────
        existing = self._store.find_similar(claim)
        record, dispute = self._arbitrator.arbitrate(record, existing)

        # ── Layer 3: Verification ───────────────────────────────────────────
        if self._verifier.should_verify(record, context_risk_level):
            record = self._verifier.verify(record)

        # ── Layer 4: Persist to hot store ───────────────────────────────────
        self._store.save(record)

        # ── Layer 5: Format structured output ──────────────────────────────
        return self._format_output(record, dispute)

    def get_records(self) -> list:
        """Return all records currently in the hot store."""
        return self._store.get_all()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _format_output(record: ConfidenceRecord, dispute: Dispute) -> EngineOutput:
        level_str = f"L{int(record.source_level)}"
        level_name = SOURCE_LEVEL_LABELS.get(record.source_level, "未知")
        score = record.confidence_score

        if dispute.flag:
            label = "中等确信度（存在同级争议）"
        elif score >= 0.85:
            label = f"高确信度（{level_name}）"
        elif score >= VERIFICATION_THRESHOLD:
            label = f"中等确信度（{level_name}）"
        else:
            label = f"低确信度（{level_name}，建议核实）"

        verified_sources = [
            s.url or s.type or f"L{int(s.level)}"
            for s in record.sources
            if isinstance(s, type(record.sources[0]))
        ]

        confidence = ConfidenceOutput(
            score=round(score, 3),
            level=level_str,
            label=label,
            verified_sources=verified_sources,
            last_verified=(record.last_verified_at or record.created_at)[:19],
        )

        caveat = None
        if score < VERIFICATION_THRESHOLD:
            caveat = "确信度低于阈值，建议通过可靠来源进一步核实。"

        # Extract reasoning if available from the most recent synthesis or contradictions
        reasoning = None
        if record.sources and record.sources[-1].type == "llm_synthesis":
            reasoning = record.sources[-1].result
        elif record.contradictions:
            # If the LLM disagreed, the reasoning is stored in contradictions
            reasoning = record.contradictions[-1].get("reason", "")

            # Since the LLM corrected the claim, let's prefix the explanation
            if reasoning.startswith("LLM disagreed: "):
                reasoning = "已修正 (模型评估): " + reasoning[15:]

        return EngineOutput(
            answer=record.claim,
            confidence=confidence,
            dispute=dispute if dispute.flag else None,
            caveat=caveat,
            record_id=record.id,
            reasoning=reasoning,
        )

