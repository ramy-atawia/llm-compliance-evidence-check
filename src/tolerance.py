"""Phase 3: how many drafts would be accepted if the quotation test allowed a tolerance?

A quote's coverage = length of its longest exact match inside the evidence (after normalisation)
divided by its own length. Coverage 1.0 is the strict test. Reads results/*.json.
usage: python src/tolerance.py "results/*.json"
"""
import csv, difflib, glob, json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import norm
from run_live import CLAUSE, evidence_text

ROWS = {r["ai_register_id"]: r for r in csv.DictReader(open("data/gc_ai_register_2026-04.csv", encoding="utf-8-sig"))}
TAUS = [1.0, 0.95, 0.9, 0.8, 0.7]


def coverage(quote, evidence):
    nq, ne = norm(quote), norm(evidence)
    if not nq:
        return 0.0
    m = difflib.SequenceMatcher(None, nq, ne, autojunk=False).find_longest_match(0, len(nq), 0, len(ne))
    return m.size / len(nq)


def main(pattern):
    recs = [r for f in sorted(glob.glob(pattern)) for r in json.load(open(f)) if r.get("draft")]
    groups = {}
    for r in recs:
        groups.setdefault((r["model"], r.get("prompt", "naive")), []).append(r)
    for g, rs in sorted(groups.items()):
        print(f"\n== {g[0]} / prompt {g[1]} ({len(rs)} drafts)")
        cov = []
        for r in rs:
            ev = evidence_text(ROWS[r["id"]])
            qs = [q["text"] for q in r["quotes"] if not (norm(q["text"]) in norm(CLAUSE) or norm(CLAUSE) in norm(q["text"]))]  # drop echoes of the requirement
            cov.append([coverage(q, ev) for q in qs])
        print("tolerance  drafts_with_all_quotes_ok (requirement echoes excluded; drafts with no other quote count as not ok)   quotes_ok")
        for t in TAUS:
            dr = sum(len(cs) > 0 and all(c >= t for c in cs) for cs in cov)
            qk = sum(c >= t for cs in cov for c in cs); qn = sum(len(cs) for cs in cov)
            print(f"{t:8.2f}  {dr:4d}/{len(rs)} ({100*dr/len(rs):.0f}%)        {qk}/{qn}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/*.json")
