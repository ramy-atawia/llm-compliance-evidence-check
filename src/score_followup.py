"""Score the ContractNLI follow-up runs.

judge  : how well each detector flags wrong verdicts: the evidence check, the support check (quotes only),
         the reviewer LLM (whole contract), and their unions. Intervals are bootstrap over contracts.
revise : the revision loop against the original drafts.

usage: python src/score_followup.py --data test.json --drafts data/cnli_drafts/SETTING \
           [--judge "res/judge/*.json"] [--revised "res/revise/*.json"] --out out.json
"""
import argparse, glob, json, random, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import score_cnli as sc


def load(pattern):
    return [r for f in sorted(glob.glob(pattern)) for r in json.load(open(f))]


def boot(rows, f, reps=4000, seed=7):
    """Bootstrap interval for k/n where f(rows) -> (k, n), resampling contracts."""
    by = {}
    for r in rows:
        by.setdefault(r["doc"], []).append(r)
    docs, rng, vals = list(by), random.Random(seed), []
    for _ in range(reps):
        s = [r for d in (rng.choice(docs) for _ in docs) for r in by[d]]
        k, n = f(s)
        if n:
            vals.append(k / n)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)] if vals else [None, None]


def judge_rows(recs):
    rows = []
    for r in recs:
        correct = r.get("parsed") and r.get("verdict") == r["gold"]
        flags = r.get("flags", ["UNPARSED"])
        rows.append({"doc": r["doc"], "correct": bool(correct), "verdict": r.get("verdict", "Invalid"),
                     "check": bool(flags), "support": r.get("support") is False,
                     "reviewer": r.get("review") is False,
                     "review_missing": r.get("parsed") and r.get("review") is None})
    return rows


DETECTORS = {"check": lambda r: r["check"], "support": lambda r: r["support"], "reviewer": lambda r: r["reviewer"],
             "check+support": lambda r: r["check"] or r["support"], "check+reviewer": lambda r: r["check"] or r["reviewer"],
             "all three": lambda r: r["check"] or r["support"] or r["reviewer"]}


def detector_stats(rows, det):
    f = DETECTORS[det]
    def m(rs, name):
        if name == "caught": return (sum(1 for r in rs if not r["correct"] and f(r)), sum(1 for r in rs if not r["correct"]))
        if name == "false_alarm": return (sum(1 for r in rs if r["correct"] and f(r)), sum(1 for r in rs if r["correct"]))
        if name == "flagged": return (sum(1 for r in rs if f(r)), len(rs))
        if name == "precision": return (sum(1 for r in rs if f(r) and not r["correct"]), sum(1 for r in rs if f(r)))
        if name == "accuracy_kept": return (sum(1 for r in rs if not f(r) and r["correct"]), sum(1 for r in rs if not f(r)))
    out = {}
    for name in ("caught", "false_alarm", "flagged", "precision", "accuracy_kept"):
        k, n = m(rows, name)
        out[name] = {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "boot_ci": boot(rows, lambda s, nm=name: m(s, nm))}
    return out


def revise_stats(orig_rows, new_rows, new_recs):
    o, n = {(r["doc"], r["key"]): r for r in orig_rows}, {(r["doc"], r["key"]): r for r in new_rows}
    keys = [k for k in o if k in n]
    rej = [k for k in keys if not o[k].get("accepted")]
    s = {"pairs": len(keys), "originally_rejected": len(rej),
         "rejected_now_accepted": sum(1 for k in rej if n[k].get("accepted")),
         "rejected_acc_before": round(sum(o[k]["correct"] for k in rej) / len(rej), 3) if rej else None,
         "rejected_acc_after": round(sum(n[k]["correct"] for k in rej) / len(rej), 3) if rej else None,
         "rounds_used": {str(i): sum(1 for r in new_recs if r.get("rounds_used") == i) for i in (0, 1, 2)}}
    only_new = [n[k] for k in keys]; only_old = [o[k] for k in keys]
    s["before"] = sc.summarise(only_old); s["after"] = sc.summarise(only_new)
    s["to_not_mentioned"] = sum(1 for k in rej if n[k]["verdict"] == "NotMentioned" and o[k]["verdict"] != "NotMentioned")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--drafts", required=True)
    ap.add_argument("--judge"); ap.add_argument("--revised"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.load(open(a.data, encoding="utf-8"))
    texts = {i: d["text"] for i, d in enumerate(data["documents"])}
    hyps = {k: v["hypothesis"] for k, v in data["labels"].items()}
    res = {}
    if a.judge:
        rows = judge_rows(load(a.judge))
        res["judge"] = {"pairs": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
                        "reviewer_unparsed": sum(1 for r in rows if r["review_missing"]),
                        "detectors": {d: detector_stats(rows, d) for d in DETECTORS}}
    if a.revised:
        cache = {}
        orig = [sc.evaluate(r, cache, texts, hyps) for r in load(a.drafts + "/[0-9]*.json")]
        new_recs = load(a.revised)
        new = [sc.evaluate(r, cache, texts, hyps) for r in new_recs]
        res["revise"] = revise_stats(orig, new, new_recs)
    json.dump(res, open(a.out, "w"), indent=1)
    if "judge" in res:
        print("judge", res["judge"]["pairs"], "pairs, accuracy", res["judge"]["accuracy"])
        for d, s in res["judge"]["detectors"].items():
            print(f"  {d:15s} caught {s['caught']['rate']} {s['caught']['boot_ci']}  false-alarm {s['false_alarm']['rate']}  "
                  f"flagged {s['flagged']['rate']}  precision {s['precision']['rate']}  acc-kept {s['accuracy_kept']['rate']}")
    if "revise" in res:
        v = res["revise"]
        print("revise", {k: v[k] for k in v if k not in ("before", "after")})
        for k in ("accuracy", "invented_quote_drafts", "rejected_by_check", "accepted_definite_wrong"):
            print(f"  {k:26s} before {v['before'][k]['rate']}  after {v['after'][k]['rate']}")


if __name__ == "__main__":
    main()
