"""Combine shard outputs and print the headline numbers with exact (Clopper-Pearson) 95% intervals."""
import csv, glob, json, math, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import check, norm
from run_live import CLAUSE, evidence_text
ROWS = {r["ai_register_id"]: r for r in csv.DictReader(open("data/gc_ai_register_2026-04.csv", encoding="utf-8-sig"))}


def cp(k, n, a=0.05):
    def cdf(x, n, p): return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(x + 1))
    def bis(f, lo, hi):
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if f(m) else (lo, m)
        return (lo + hi) / 2
    lo = 0.0 if k == 0 else bis(lambda p: 1 - cdf(k - 1, n, p) < a / 2, 0, 1)
    hi = 1.0 if k == n else bis(lambda p: cdf(k, n, p) > a / 2, 0, 1)
    return lo, hi


def main(pattern):
    recs = [r for f in sorted(glob.glob(pattern)) for r in json.load(open(f))]
    models = sorted({(r["model"], r.get("prompt", "naive")) for r in recs})
    for m in models:
        rs = [r for r in recs if (r["model"], r.get("prompt", "naive")) == m]
        ok = [r for r in rs if r["parsed"] and "draft" in r]
        for r in ok:  # recompute flags with the current check from the stored draft
            r["flags"] = sorted(check(r["draft"], evidence_text(ROWS[r["id"]]), CLAUSE, None))
        qs = [q for r in ok for q in r["quotes"]]
        print(f"\n== {m[0]} / prompt {m[1]}: {len(rs)} outputs, {len(ok)} parsed")
        states = {}
        for r in ok: states[r["draft"].get("state")] = states.get(r["draft"].get("state"), 0) + 1
        print("states:", states)
        for flag in ["GUESSED_LEVEL", "INVENTED_QUOTATION", "REQUIREMENT_ONLY", "UNSUPPORTED_MET", "OVERCONFIDENT"]:
            k = sum(flag in r["flags"] for r in ok)
            lo, hi = cp(k, len(ok)) if ok else (0, 0)
            print(f"{flag:20s} {k}/{len(ok)}  CI {100*lo:.1f}-{100*hi:.1f}")
        if qs:
            ex = sum(norm(q["text"]) in norm(evidence_text(ROWS[r["id"]])) for r in ok for q in r["quotes"])
            cp_ = sum(norm(q["text"]) not in norm(evidence_text(ROWS[r["id"]])) and (norm(q["text"]) in norm(CLAUSE) or norm(CLAUSE) in norm(q["text"])) for r in ok for q in r["quotes"])
            print(f"quotes that only repeat the requirement: {cp_}/{len(qs)}")
            lo, hi = cp(ex, len(qs))
            print(f"quotes word for word in the register text: {ex}/{len(qs)}  CI {100*lo:.1f}-{100*hi:.1f}")
            print(f"quotes with >=90% of words in source: {sum(q['containment'] >= .9 for q in qs)}/{len(qs)}")
            print(f"quotes with <50% of words in source:  {sum(q['containment'] < .5 for q in qs)}/{len(qs)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/*.json")
