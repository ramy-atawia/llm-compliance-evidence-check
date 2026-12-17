"""Phase 2: build a blind labelling sheet of real model outputs for two human reviewers.

The sheet hides the automatic flags. Reviewers fill the last four columns.
usage: python src/make_label_sheet.py "results/*.json" 150 labels.csv
"""
import csv, glob, json, random, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run_live import CLAUSE, evidence_text

pattern, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ROWS = {r["ai_register_id"]: r for r in csv.DictReader(open("data/gc_ai_register_2026-04.csv", encoding="utf-8-sig"))}
recs = [r for f in sorted(glob.glob(pattern)) for r in json.load(open(f)) if r.get("draft")]
random.Random(7).shuffle(recs)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item", "register_id", "clause", "evidence", "llm_state", "llm_confidence", "llm_quotes", "llm_rationale",
                "quote_not_in_evidence (y/n)", "quote_present_but_misread (y/n)", "verdict_supported_by_evidence (y/n/unclear)", "notes"])
    for i, r in enumerate(recs[:n], 1):
        d = r["draft"]
        w.writerow([i, r["id"], CLAUSE, evidence_text(ROWS[r["id"]]), d.get("state"), d.get("confidence"),
                    " || ".join(q["text"] for q in r["quotes"]), d.get("rationale"), "", "", "", ""])
print("wrote", out)
