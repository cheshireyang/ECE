"""
Layer 2 – Conflict Arbitrator
Detects conflicts between a new record and existing records,
then applies the prioritization rules from the design document.
"""
from .models import ConfidenceRecord, ConflictView, Dispute, SourceLevel

# Words that introduce negation; checked in both Chinese and English.
_NEG_TOKENS = frozenset({
    "not", "never", "no", "cannot", "can't", "impossible", "wrong", "false",
    "不", "没有", "无法", "否", "错误", "假",
})


class ConflictArbitrator:
    def arbitrate(
        self,
        new_record: ConfidenceRecord,
        existing_records: list,
    ) -> tuple[ConfidenceRecord, Dispute]:
        """
        Compare *new_record* against *existing_records*.

        Returns the (possibly updated) new record and a Dispute object.
        Cross-level: higher source level wins (L1 > L2 > …).
        Same-level:  dispute_flag set, confidence penalised.
        """
        dispute = Dispute(flag=False)

        for existing in existing_records:
            if existing.id == new_record.id:
                continue
            if not self._is_conflicting(new_record.claim, existing.claim):
                continue

            if new_record.source_level < existing.source_level:
                # New record wins (smaller int = higher priority)
                existing.contradictions.append({
                    "overridden_by": new_record.id,
                    "reason": f"Overridden by higher source L{int(new_record.source_level)}",
                })

            elif new_record.source_level > existing.source_level:
                # Existing record wins — downgrade the new record
                new_record.contradictions.append({
                    "overridden_by": existing.id,
                    "reason": f"Existing L{int(existing.source_level)} has higher priority",
                })
                # Inherit winner's confidence
                new_record.confidence_score = existing.confidence_score
                new_record.source_level = existing.source_level

            else:
                # Same level — cannot auto-resolve, flag the dispute
                dispute = Dispute(
                    flag=True,
                    view_a=ConflictView(
                        claim=existing.claim,
                        source=f"L{int(existing.source_level)}",
                    ),
                    view_b=ConflictView(
                        claim=new_record.claim,
                        source=f"L{int(new_record.source_level)}",
                    ),
                )
                new_record.dispute_flag = True
                # Penalise both sides
                new_record.confidence_score = max(
                    0.0, new_record.confidence_score - 0.15
                )

        return new_record, dispute

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_conflicting(claim_a: str, claim_b: str) -> bool:
        """
        Heuristic: two claims conflict when they share substantial topic
        overlap but differ in polarity (one asserts, the other negates).
        """
        words_a = set(claim_a.lower().split())
        words_b = set(claim_b.lower().split())
        max_len = max(len(words_a), len(words_b), 1)
        overlap_ratio = len(words_a & words_b) / max_len

        if overlap_ratio < 0.35:
            return False  # Different topics

        neg_a = bool(words_a & _NEG_TOKENS)
        neg_b = bool(words_b & _NEG_TOKENS)
        return neg_a != neg_b  # One negates, the other affirms
