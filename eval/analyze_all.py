import json

for method in ['vanilla', 'cot', 'search']:
    with open('results/%s_results.json' % method) as f:
        data = json.load(f)
    wrong = []
    for d in data:
        v = d.get("pred_verdict", d.get("predicted_verdict", ""))
        g = d["gold_label"]
        if v == "uncertain":
            pass
        elif (g == "true" and v == "refuted") or (g == "false" and v == "confirmed"):
            wrong.append(d)
    print("%s: wrong=%d" % (method, len(wrong)))
    for d in wrong:
        v = d.get("pred_verdict", d.get("predicted_verdict", ""))
        c = d.get("pred_confidence", d.get("confidence", 0))
        print("  WRONG %s: %s gold=%s pred=%s conf=%.2f" % (d["id"], d["claim"][:60], d["gold_label"], v, c))
