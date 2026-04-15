import json
from collections import Counter

with open("/home/yangdekun/test/eval/results/ece_results.json") as f:
    data = json.load(f)

verdicts = [d["pred_verdict"] for d in data]
print("Verdict distribution:", Counter(verdicts))

wrong = []
uncertain = []
for d in data:
    v = d["pred_verdict"]
    g = d["gold_label"]
    if v == "uncertain":
        uncertain.append(d)
    elif (g == "true" and v == "refuted") or (g == "false" and v == "confirmed"):
        wrong.append(d)

print("Wrong: %d, Uncertain: %d" % (len(wrong), len(uncertain)))
print()
for u in uncertain:
    print("  UNCERTAIN %s: %s gold=%s conf=%.2f src=%s" % (u["id"], u["claim"][:70], u["gold_label"], u["pred_confidence"], u["source_level"]))
print()
for w in wrong:
    print("  WRONG %s: %s gold=%s pred=%s conf=%.2f src=%s" % (w["id"], w["claim"][:70], w["gold_label"], w["pred_verdict"], w["pred_confidence"], w["source_level"]))

src_levels = Counter(d["source_level"] for d in data)
print("\nSource levels:", dict(sorted(src_levels.items())))

domains = Counter(d["domain"] for d in data)
print("Domains:", dict(sorted(domains.items())))

diff = Counter(d["difficulty"] for d in data)
print("Difficulty:", dict(sorted(diff.items())))

# Selective accuracy: exclude uncertain, compute accuracy on rest
certain = [d for d in data if d["pred_verdict"] != "uncertain"]
certain_correct = sum(1 for d in certain if (d["gold_label"] == "true" and d["pred_verdict"] == "confirmed") or (d["gold_label"] == "false" and d["pred_verdict"] == "refuted"))
print("\nSelective accuracy: %.4f (%d/%d), coverage: %.4f (%d/%d)" % (certain_correct/len(certain), certain_correct, len(certain), len(certain)/len(data), len(certain), len(data)))
