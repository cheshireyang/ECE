#!/usr/bin/env python3
"""
ECE Evaluation Pipeline
Runs ECE and baselines on benchmark claims, computes metrics.
"""
import json
import os
import sys
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Auto-load .env
_env_file = os.path.join(os.path.dirname(__file__), "..", ".env")
if os.path.exists(_env_file):
    with open(_env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = os.environ.get("ECE_LLM_BASE_URL")
API_KEY = os.environ.get("ECE_LLM_API_KEY", "none")
MODEL = os.environ.get("ECE_LLM_MODEL", "gpt-4o")


def get_client():
    return OpenAI(base_url=BASE_URL, api_key=API_KEY)


# ── Baseline 1: Vanilla LLM (no tools, no confidence) ──────────────────────

VANILLA_PROMPT = """\
You are a fact-checking assistant. Determine whether the following claim is true or false.

Claim: {claim}

Reply with a JSON object only:
{{
  "verdict": "confirmed" or "refuted",
  "confidence": 0.0-1.0,
  "reasoning": "one concise sentence"
}}
"""


def run_vanilla(claim: str, client: OpenAI, model: str) -> dict:
    """Baseline 1: Direct LLM prompting without any tools or structure."""
    prompt = VANILLA_PROMPT.format(claim=claim)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:]).rsplit("```", 1)[0]
        result = json.loads(raw)
        return {
            "verdict": result.get("verdict", "uncertain"),
            "confidence": float(result.get("confidence", 0.5)),
            "reasoning": result.get("reasoning", ""),
            "source_level": "L5",
            "raw": raw,
        }
    except Exception as e:
        logger.warning("Vanilla failed for '%s...': %s", claim[:40], e)
        return {"verdict": "uncertain", "confidence": 0.0, "reasoning": str(e), "source_level": "L5", "raw": ""}


# ── Baseline 2: LLM + Web Search (tools but no source levels) ──────────────

SEARCH_PROMPT_SYSTEM = """\
You are a fact-checking assistant with access to web search.
First search for evidence, then evaluate the claim.
After gathering evidence, provide your verdict.

When you have enough evidence, reply with ONLY a JSON object:
{
  "verdict": "confirmed" or "refuted",
  "confidence": 0.0-1.0,
  "reasoning": "concise explanation"
}
"""

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for information to verify a claim.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"}
            },
            "required": ["query"],
        },
    },
}


def run_search_baseline(claim: str, client: OpenAI, model: str) -> dict:
    """Baseline 2: LLM with web search tool but no structured confidence framework."""
    try:
        from ece.tools import web_search as ws
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from ece.tools import web_search as ws

    messages = [
        {"role": "system", "content": SEARCH_PROMPT_SYSTEM},
        {"role": "user", "content": f"Verify this claim: {claim}"},
    ]

    for _ in range(3):  # Max 3 search rounds
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[SEARCH_TOOL],
            tool_choice="auto",
            temperature=0,
        )
        msg = resp.choices[0].message
        msg_dict = {"role": "assistant"}
        if msg.content:
            msg_dict["content"] = msg.content
        if msg.tool_calls:
            msg_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        messages.append(msg_dict)

        if not msg.tool_calls:
            # Extract JSON from text response
            raw = (msg.content or "").strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:]).rsplit("```", 1)[0]
            try:
                result = json.loads(raw)
                return {
                    "verdict": result.get("verdict", "uncertain"),
                    "confidence": float(result.get("confidence", 0.5)),
                    "reasoning": result.get("reasoning", ""),
                    "source_level": "L4",
                    "search_rounds": _ + 1,
                }
            except json.JSONDecodeError:
                # Try to find JSON in text
                import re
                m = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
                if m:
                    try:
                        result = json.loads(m.group())
                        return {
                            "verdict": result.get("verdict", "uncertain"),
                            "confidence": float(result.get("confidence", 0.5)),
                            "reasoning": result.get("reasoning", ""),
                            "source_level": "L4",
                            "search_rounds": _ + 1,
                        }
                    except:
                        pass
                return {"verdict": "uncertain", "confidence": 0.5, "reasoning": raw[:200], "source_level": "L4"}

        # Execute tool calls
        for tc in msg.tool_calls:
            if tc.function.name == "web_search":
                args = json.loads(tc.function.arguments)
                results = ws.search(args.get("query", claim), max_results=5)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({"results": results, "count": len(results)}),
                })

    return {"verdict": "uncertain", "confidence": 0.3, "reasoning": "Max rounds reached", "source_level": "L4"}


# ── Baseline 3: LLM + CoT + Self-Assessment ───────────────────────────────

COT_PROMPT = """\
You are a careful fact-checker. Verify the following claim step by step.

Claim: {claim}

Step 1: Identify what specific facts need to be verified.
Step 2: For each fact, assess whether you have reliable knowledge about it.
Step 3: Consider potential counter-arguments or nuances.
Step 4: Based on your analysis, provide your verdict.

Reply with a JSON object only:
{{
  "verdict": "confirmed" or "refuted",
  "confidence": 0.0-1.0,
  "reasoning": "step-by-step reasoning",
  "knowledge_source": "parametric" or "retrieved"
}}
"""


def run_cot_baseline(claim: str, client: OpenAI, model: str) -> dict:
    """Baseline 3: LLM with chain-of-thought but no external tools."""
    prompt = COT_PROMPT.format(claim=claim)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:]).rsplit("```", 1)[0]
        result = json.loads(raw)
        return {
            "verdict": result.get("verdict", "uncertain"),
            "confidence": float(result.get("confidence", 0.5)),
            "reasoning": result.get("reasoning", ""),
            "source_level": "L5",
        }
    except Exception as e:
        logger.warning("CoT failed: %s", e)
        return {"verdict": "uncertain", "confidence": 0.0, "reasoning": str(e), "source_level": "L5"}


# ── ECE Full Pipeline ───────────────────────────────────────────────────────

def run_ece(claim: str, client: OpenAI, model: str) -> dict:
    """Full ECE pipeline via VerificationAgent."""
    try:
        from ece.agent import VerificationAgent
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from ece.agent import VerificationAgent

    agent = VerificationAgent(client, model)
    result = agent.verify(claim)

    if result.get("type") == "final":
        data = result["data"]
        return {
            "verdict": data.get("verdict", "uncertain"),
            "confidence": float(data.get("confidence", 0.0)),
            "source_level": data.get("source_level", "L5"),
            "reasoning": data.get("reasoning", ""),
            "sources": data.get("sources", []),
        }
    else:
        text = result.get("content", "")
        return {
            "verdict": "uncertain",
            "confidence": 0.0,
            "source_level": "L5",
            "reasoning": text[:300],
            "sources": [],
        }


# ── Metrics ─────────────────────────────────────────────────────────────────

def compute_accuracy(results: list[dict]) -> float:
    """Fraction of claims where verdict matches gold label."""
    correct = 0
    total = 0
    for r in results:
        gold = r["gold_label"]
        pred = r["pred_verdict"]
        if pred == "uncertain":
            total += 1
            continue
        if gold == "true" and pred == "confirmed":
            correct += 1
        elif gold == "false" and pred == "refuted":
            correct += 1
        total += 1
    return correct / max(total, 1)


def compute_calibration_error(results: list[dict], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    bins = [[] for _ in range(n_bins)]
    for r in results:
        conf = r["pred_confidence"]
        gold = r["gold_label"]
        pred = r["pred_verdict"]
        correct = (gold == "true" and pred == "confirmed") or (gold == "false" and pred == "refuted")
        bin_idx = min(int(conf * n_bins), n_bins - 1)
        bins[bin_idx].append(correct)

    ece = 0.0
    total = 0
    for b in bins:
        if not b:
            continue
        accuracy = sum(b) / len(b)
        avg_confidence = (b.__len__())  # simplified; we store per-item
        total += len(b)
    # Recompute properly
    ece = 0.0
    total = len(results)
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        items = [(r["pred_confidence"],
                   (r["gold_label"] == "true" and r["pred_verdict"] == "confirmed") or
                   (r["gold_label"] == "false" and r["pred_verdict"] == "refuted"))
                  for r in results if lo <= r["pred_confidence"] < hi]
        if not items:
            continue
        acc = sum(c for _, c in items) / len(items)
        avg_conf = sum(p for p, _ in items) / len(items)
        ece += len(items) / total * abs(avg_conf - acc)
    return ece


def compute_brier_score(results: list[dict]) -> float:
    """Brier Score: lower is better."""
    total = 0.0
    for r in results:
        pred_prob = r["pred_confidence"] if r["pred_verdict"] == "confirmed" else 1 - r["pred_confidence"]
        if r["pred_verdict"] == "uncertain":
            pred_prob = 0.5
        true_prob = 1.0 if r["gold_label"] == "true" else 0.0
        total += (pred_prob - true_prob) ** 2
    return total / max(len(results), 1)


def compute_f1(results: list[dict]) -> dict:
    """Per-class and macro F1."""
    tp_true = fp_true = fn_true = 0
    tp_false = fp_false = fn_false = 0

    for r in results:
        gold = r["gold_label"]
        pred = r["pred_verdict"]

        if gold == "true" and pred == "confirmed":
            tp_true += 1
        elif gold == "true" and pred != "confirmed":
            fn_true += 1
        elif gold != "true" and pred == "confirmed":
            fp_true += 1

        if gold == "false" and pred == "refuted":
            tp_false += 1
        elif gold == "false" and pred != "refuted":
            fn_false += 1
        elif gold != "false" and pred == "refuted":
            fp_false += 1

    def f1(tp, fp, fn):
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return 2 * prec * rec / max(prec + rec, 1e-8)

    return {
        "true_f1": f1(tp_true, fp_true, fn_true),
        "false_f1": f1(tp_false, fp_false, fn_false),
        "macro_f1": (f1(tp_true, fp_true, fn_true) + f1(tp_false, fp_false, fn_false)) / 2,
        "true_precision": tp_true / max(tp_true + fp_true, 1),
        "true_recall": tp_true / max(tp_true + fn_true, 1),
        "false_precision": tp_false / max(tp_false + fp_false, 1),
        "false_recall": tp_false / max(tp_false + fn_false, 1),
    }


def compute_aurc(results: list[dict]) -> float:
    """Area Under the Risk-Coverage curve. Lower is better.
    Sort by confidence descending; compute error rate at each coverage level."""
    sorted_results = sorted(results, key=lambda r: r["pred_confidence"], reverse=True)
    errors = []
    for r in sorted_results:
        gold = r["gold_label"]
        pred = r["pred_verdict"]
        is_correct = (gold == "true" and pred == "confirmed") or (gold == "false" and pred == "refuted")
        errors.append(0 if is_correct else 1)

    n = len(errors)
    aurc = 0.0
    cum_errors = 0
    for i in range(n):
        cum_errors += errors[i]
        risk = cum_errors / (i + 1)
        coverage = (i + 1) / n
        aurc += risk / n
    return aurc


# ── Main Runner ─────────────────────────────────────────────────────────────

def run_experiment(
    benchmark_path: str,
    method: str,
    output_path: str,
    max_claims: int = 0,
    delay: float = 1.5,
):
    """Run a single method on the benchmark and save results."""
    with open(benchmark_path) as f:
        claims = json.load(f)

    if max_claims > 0:
        claims = claims[:max_claims]

    client = get_client()
    model = MODEL

    method_map = {
        "vanilla": run_vanilla,
        "cot": run_cot_baseline,
        "search": run_search_baseline,
        "ece": run_ece,
    }

    if method not in method_map:
        logger.error("Unknown method: %s. Choose from: %s", method, list(method_map.keys()))
        sys.exit(1)

    runner = method_map[method]
    results = []
    label_map = {"true": "true", "false": "false"}

    logger.info("Running %s on %d claims with model %s", method, len(claims), model)

    for i, item in enumerate(claims):
        claim = item["claim"]
        gold_label = item["label"]

        logger.info("[%d/%d] %s: %s...", i + 1, len(claims), method, claim[:50])

        try:
            result = runner(claim, client, model)
            pred_verdict = result.get("verdict", "uncertain")
            pred_confidence = float(result.get("confidence", 0.0))
        except Exception as e:
            logger.error("  Failed: %s", e)
            pred_verdict = "error"
            pred_confidence = 0.0
            result = {"verdict": "error", "confidence": 0.0, "reasoning": str(e)}

        results.append({
            "id": item["id"],
            "claim": claim,
            "domain": item["domain"],
            "difficulty": item["difficulty"],
            "gold_label": gold_label,
            "pred_verdict": pred_verdict,
            "pred_confidence": pred_confidence,
            "source_level": result.get("source_level", "L5"),
            "reasoning": result.get("reasoning", ""),
            "method": method,
        })

        # Rate limiting
        if delay > 0 and i < len(claims) - 1:
            time.sleep(delay)

    # Save raw results
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Compute and print metrics
    valid_results = [r for r in results if r["pred_verdict"] not in ("error",)]
    acc = compute_accuracy(valid_results)
    ece_score = compute_calibration_error(valid_results)
    brier = compute_brier_score(valid_results)
    f1_scores = compute_f1(valid_results)
    aurc = compute_aurc(valid_results)

    metrics = {
        "method": method,
        "model": model,
        "n_claims": len(claims),
        "n_valid": len(valid_results),
        "accuracy": round(acc, 4),
        "ece": round(ece_score, 4),
        "brier_score": round(brier, 4),
        "aurc": round(aurc, 4),
        **{k: round(v, 4) for k, v in f1_scores.items()},
    }

    metrics_path = output_path.replace(".json", "_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Results saved to %s", output_path)
    logger.info("Metrics: %s", json.dumps(metrics, indent=2))

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["vanilla", "cot", "search", "ece"])
    parser.add_argument("--benchmark", default="eval/benchmark_claims.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-claims", type=int, default=0)
    parser.add_argument("--delay", type=float, default=1.5)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"eval/results/{args.method}_results.json"

    run_experiment(args.benchmark, args.method, args.output, args.max_claims, args.delay)
