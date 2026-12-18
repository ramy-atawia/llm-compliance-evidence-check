"""Score the decision-model leg and compare its probability with the stated confidence and the evidence check.

usage: python src/decision_score.py --data test.json --test "res/test/*.json" --dev "res/dev/*.json" \
           --drafts data/cnli_drafts/qwen3-8b_plain [--aireg "res/aireg/*.json" --items items.json] --out out.json
Temperature: one scalar fitted on the dev contracts (grid search on log loss), applied to the test contracts.
"""
import argparse, glob, json, math, random, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import score_cnli as sc

CL = ["Entailment", "Contradiction", "NotMentioned"]


def softmax(v, T=1.0):
    m = max(v); e = [math.exp((x - m) / T) for x in v]; s = sum(e); return [x / s for x in e]


def fit_temperature(rows):
    """rows: list of (logits, gold_index). Grid search for the temperature with the smallest log loss."""
    best, bt = None, 1.0
    for T in [x / 20 for x in range(4, 161)]:
        ll = -sum(math.log(max(softmax(l, T)[g], 1e-12)) for l, g in rows) / len(rows)
        if best is None or ll < best: best, bt = ll, T
    return bt


def auroc(pos, neg):
    """Probability that a random positive scores above a random negative (ties half)."""
    if not pos or not neg: return None
    s = 0.0
    for p in pos:
        for n in neg: s += 1.0 if p > n else 0.5 if p == n else 0.0
    return s / (len(pos) * len(neg))


def boot(rows, f, reps=2000, seed=7):
    by = {}
    for r in rows: by.setdefault(r["doc"], []).append(r)
    ks, rng, vals = list(by), random.Random(seed), []
    for _ in range(reps):
        s = [r for d in (rng.choice(ks) for _ in ks) for r in by[d]]
        v = f(s)
        if v is not None: vals.append(v)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)] if vals else [None, None]


def load(pattern):
    return [r for f in sorted(glob.glob(pattern)) for r in json.load(open(f)) if "probabilities" in r or "skipped" in r]


def cnli(a):
    test = load(a.test); dev = [r for r in load(a.dev) if "logits" in r] if a.dev else []
    skipped = sorted({r["doc"] for r in test if "skipped" in r}); test = [r for r in test if "logits" in r]
    T = fit_temperature([(r["logits"], CL.index(r["gold"])) for r in dev]) if dev else 1.0
    rows = []
    for r in test:
        p = softmax(r["logits"], T); k = max(range(3), key=lambda i: p[i])
        rows.append({"doc": r["doc"], "key": r["key"], "gold": r["gold"], "verdict": CL[k], "conf": p[k], "correct": CL[k] == r["gold"]})
    res = {"temperature": T, "dev_pairs": len(dev), "pairs": len(rows), "skipped_contracts": skipped}
    acc = lambda s: sum(r["correct"] for r in s) / len(s) if s else None
    res["accuracy"] = {"value": round(acc(rows), 3), "boot_ci": boot(rows, acc)}
    res["macro_f1"] = round(sc.macro_f1([{"gold": r["gold"], "verdict": r["verdict"]} for r in rows]), 3)
    au = lambda s: auroc([r["conf"] for r in s if r["correct"]], [r["conf"] for r in s if not r["correct"]])
    res["auroc_prob_right_vs_wrong"] = {"value": round(au(rows), 3), "boot_ci": boot(rows, au, 500)}
    srt = sorted(rows, key=lambda r: -r["conf"])
    res["accuracy_at_coverage"] = {str(c): round(acc(srt[: int(len(srt) * c)]), 3) for c in (0.25, 0.5, 0.75, 1.0)}
    ece = 0.0
    for lo in [i / 10 for i in range(10)]:
        b = [r for r in rows if lo <= r["conf"] < lo + 0.1 or (lo == 0.9 and r["conf"] == 1.0)]
        if b: ece += len(b) / len(rows) * abs(acc(b) - sum(r["conf"] for r in b) / len(b))
    res["ece"] = round(ece, 3)
    # compare with the generative draft of the same pair (stated confidence and the evidence check)
    if a.drafts:
        data = json.load(open(a.data, encoding="utf-8"))
        texts = {i: d["text"] for i, d in enumerate(data["documents"])}; hyps = {k: v["hypothesis"] for k, v in data["labels"].items()}
        drafts, cache = {}, {}
        for f in sorted(glob.glob(a.drafts + "/[0-9]*.json")):
            for rec in json.load(open(f)): drafts[(rec["doc"], rec["key"])] = sc.evaluate(rec, cache, texts, hyps)
        joint = []
        for r in rows:
            d = drafts.get((r["doc"], r["key"]))
            if d is None or not d["parsed"]: continue
            rec = None
            joint.append({**r, "llm_verdict": d["verdict"], "llm_correct": d["correct"], "llm_accepted": bool(d.get("accepted"))})
        agree = [r for r in joint if r["llm_verdict"] == r["verdict"]]; dis = [r for r in joint if r["llm_verdict"] != r["verdict"]]
        res["vs_llm_draft"] = {"pairs": len(joint), "llm_accuracy": round(sum(r["llm_correct"] for r in joint) / len(joint), 3),
                               "decision_accuracy": round(acc(joint), 3), "agree": len(agree),
                               "accuracy_when_agree": round(acc(agree), 3) if agree else None, "accuracy_when_disagree_decision": round(acc(dis), 3) if dis else None,
                               "accuracy_when_disagree_llm": round(sum(r["llm_correct"] for r in dis) / len(dis), 3) if dis else None,
                               "accepted_by_check_and_agree": len([r for r in agree if r["llm_accepted"]]),
                               "accuracy_accepted_and_agree": (lambda s: round(acc(s), 3) if s else None)([r for r in agree if r["llm_accepted"]])}
    return res


def aireg(a):
    items = {it["id"]: it for it in json.load(open(a.items))}
    recs = load(a.aireg); skipped = [r["id"] for r in recs if "skipped" in r]; recs = [r for r in recs if "probabilities" in r]
    import aireg as ar
    rows = []
    for r in recs:
        p = r["probabilities"]; it = items[r["id"]]; k = max(range(5), key=lambda i: p[i]); exp = sum(p[i] * (i + 1) for i in range(5))
        rows.append({"use": it["use"], "id": r["id"], "human": it["human_median"], "score": k + 1, "expected": exp,
                     "conf": p[k], "within1": abs(k + 1 - it["human_median"]) <= 1, "exact": abs(k + 1 - it["human_median"]) < .5,
                     "wrong": abs(k + 1 - it["human_median"]) >= 2})
    f = lambda key: (lambda s: sum(r[key] for r in s) / len(s) if s else None)
    res = {"items": len(rows), "skipped": skipped}
    for key in ("within1", "exact"):
        res[key] = {"value": round(f(key)(rows), 3), "boot_ci": ar.boot(rows, f(key))}
    sp = lambda s: ar.spearman([r["expected"] for r in s], [r["human"] for r in s])
    res["spearman_expected_score"] = {"value": round(sp(rows), 3), "boot_ci": ar.boot(rows, sp)}
    res["auroc_prob_right_vs_wrong"] = round(auroc([r["conf"] for r in rows if not r["wrong"]], [r["conf"] for r in rows if r["wrong"]]) or float("nan"), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--test"); ap.add_argument("--dev"); ap.add_argument("--drafts")
    ap.add_argument("--aireg"); ap.add_argument("--items"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = {}
    if a.test: out["cnli"] = cnli(a)
    if a.aireg: out["aireg"] = aireg(a)
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
