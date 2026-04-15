"""
Layer 5 – Output Formatter
Renders an EngineOutput as human-readable text or JSON.
"""
import json

from .models import EngineOutput


def format_pretty(output: EngineOutput) -> str:
    score = output.confidence.score
    filled = int(score * 20)
    bar = "█" * filled + "░" * (20 - filled)

    lines = [
        "",
        "=" * 62,
        f"  答案:   {output.answer}",
        "=" * 62,
        f"  确信度: [{bar}] {score:.1%}",
        f"  等级:   {output.confidence.level}  {output.confidence.label}",
    ]

    if output.confidence.verified_sources:
        src = ", ".join(output.confidence.verified_sources)
        lines.append(f"  来源:   {src}")

    if output.confidence.last_verified:
        lines.append(f"  验证时间: {output.confidence.last_verified}")

    if output.dispute:
        lines += [
            "",
            "  ⚠  存在争议（同级来源冲突）:",
            f"     观点 A: {output.dispute.view_a.claim}  [{output.dispute.view_a.source}]",
            f"     观点 B: {output.dispute.view_b.claim}  [{output.dispute.view_b.source}]",
        ]

    if output.caveat:
        lines.append(f"\n  注意: {output.caveat}")

    # Fallback reasoning output
    if hasattr(output, 'reasoning') and output.reasoning:
        lines.append(f"  说明: {output.reasoning}")

    lines += [f"  记录 ID: {output.record_id}", "=" * 62, ""]
    return "\n".join(lines)


def format_json(output: EngineOutput) -> str:
    d: dict = {
        "answer": output.answer,
        "confidence": {
            "score": output.confidence.score,
            "level": output.confidence.level,
            "label": output.confidence.label,
            "verified_sources": output.confidence.verified_sources,
            "last_verified": output.confidence.last_verified,
        },
        "dispute": None,
        "caveat": output.caveat,
        "record_id": output.record_id,
    }
    if hasattr(output, 'reasoning') and output.reasoning:
        d["reasoning"] = output.reasoning
    if output.dispute and output.dispute.flag:
        d["dispute"] = {
            "flag": True,
            "view_a": {
                "claim": output.dispute.view_a.claim,
                "source": output.dispute.view_a.source,
            },
            "view_b": {
                "claim": output.dispute.view_b.claim,
                "source": output.dispute.view_b.source,
            },
        }
    return json.dumps(d, ensure_ascii=False, indent=2)
