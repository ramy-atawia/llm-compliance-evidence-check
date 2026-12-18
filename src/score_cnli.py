"""Score ContractNLI runs: verdict accuracy, quotation fidelity, agreement of quotes with the
gold evidence spans, and how well the deterministic evidence check separates right from wrong verdicts.

usage: python src/score_cnli.py --data DIR/contract-nli/test.json "results/*.json" [--out summary.json]

Pairs of one contract are not independent, so the intervals on the headline rates come from a
bootstrap over contracts (4,000 resamples, seed 7). Exact Clopper-Pearson intervals are given for counts.
"""
import argparse, glob, json, math, random, re, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import check, norm

CLASSES = ["Entailment", "Contradiction", "NotMentioned"]


def cp(k, n, a=0.05):
    def cdf(x, n, p): return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(x + 1))
    def bis(f, lo, hi):
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if f(m) else (lo, m)
        return (lo + hi) / 2
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else bis(lambda p: 1 - cdf(k - 1, n, p) < a / 2, 0, 1)
    hi = 1.0 if k == n else bis(lambda p: cdf(k, n, p) > a / 2, 0, 1)
    return lo, hi


def norm_index(text):
    """Normalised text (as `norm`) and, for each of its characters, the offset in the original text."""
    chars, idx = [], []
    for i, ch in enumerate(text):
        for c in ch.lower():
            if re.match(r"[^\W_]", c):
                chars.append(c); idx.append(i)
    return "".join(chars), idx


def locate(quote, ntext, idx):
    """All (start, end) offsets in the original text where the quote occurs, ignoring case, spacing and punctuation."""
    nq = norm(quote)
    out, pos = [], ntext.find(nq) if nq else -1
    while pos != -1:
        out.append((idx[pos], idx[pos + len(nq) - 1] + 1))
        pos = ntext.find(nq, pos + 1)
    return out


def overlaps(spans, gold):
    return any(s < ge and gs < e for (s, e) in spans for (gs, ge) in gold)


def draft_for_check(rec):
    """ContractNLI has no impact level. Any definite verdict (entailment or contradiction) needs a verified quote."""
    d = rec["draft"]
    # a quote with no letters or digits (a lone "." or a list marker) carries no content: ignore it
    quotes = [q for q in (d.get("quotes") if isinstance(d.get("quotes"), list) else []) if isinstance(q, str) and norm(q)]
    return {"state": "unable_to_determine" if rec["verdict"] in ("NotMentioned", "Invalid") else "met",
            "confidence": d.get("confidence"), "quotes": quotes}


def evaluate(rec, doc_cache, texts, hyps):
    """Add per-pair measurements to a record."""
    r = {"doc": rec["doc"], "key": rec["key"], "gold": rec["gold"], "parsed": rec["parsed"]}
    r["verdict"] = rec.get("verdict", "Invalid") if rec["parsed"] else "Invalid"
    r["correct"] = r["verdict"] == rec["gold"]
    if not rec["parsed"]:
        r.update(flags=["UNPARSED"], quotes=0, verbatim=0, echo=0, invented=0, hit_quotes=0)
        return r
    text = texts[rec["doc_index"]]
    if rec["doc_index"] not in doc_cache:
        doc_cache[rec["doc_index"]] = norm_index(text)
    ntext, idx = doc_cache[rec["doc_index"]]
    d = draft_for_check(rec)
    flags = set(check(d, text, hyps[rec["key"]], "n/a"))
    conf = d["confidence"]
    quotes = [q for q in d["quotes"] if isinstance(q, str) and norm(q)]
    verified = [q for q in quotes if norm(q) in ntext]
    if isinstance(conf, (int, float)) and conf >= 0.8 and rec["verdict"] in ("Entailment", "Contradiction") and not verified:
        flags.add("OVERCONFIDENT")
    if rec["verdict"] == "Invalid":
        flags.add("INVALID_VERDICT")
    nh = norm(hyps[rec["key"]])
    r["flags"] = sorted(flags)
    r["quotes"] = len(quotes)
    r["verbatim"] = len(verified)
    r["echo"] = sum(1 for q in quotes if norm(q) not in ntext and (norm(q) in nh or nh in norm(q)))
    r["invented"] = len(quotes) - r["verbatim"] - r["echo"]
    gold = [tuple(s) for s in rec["gold_spans"]]
    r["hit_quotes"] = sum(1 for q in verified if overlaps(locate(q, ntext, idx), gold)) if gold else 0
    r["has_hit"] = r["hit_quotes"] > 0
    r["accepted"] = not flags
    return r


def rate(rows, f, g=lambda r: True):
    sel = [r for r in rows if g(r)]
    return (sum(1 for r in sel if f(r)), len(sel))


def macro_f1(rows):
    f1s = []
    for c in CLASSES:
        tp = sum(1 for r in rows if r["gold"] == c and r["verdict"] == c)
        fp = sum(1 for r in rows if r["gold"] != c and r["verdict"] == c)
        fn = sum(1 for r in rows if r["gold"] == c and r["verdict"] != c)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s)


METRICS = {
    "accuracy": lambda rows: rate(rows, lambda r: r["correct"]),
    "invented_quote_drafts": lambda rows: rate(rows, lambda r: r["invented"] > 0),
    "requirement_only_drafts": lambda rows: rate(rows, lambda r: "REQUIREMENT_ONLY" in r["flags"]),
    "unsupported_definite": lambda rows: rate(rows, lambda r: "UNSUPPORTED_MET" in r["flags"]),
    "rejected_by_check": lambda rows: rate(rows, lambda r: not r.get("accepted", False)),
    "accuracy_accepted": lambda rows: rate(rows, lambda r: r["correct"], lambda r: r.get("accepted", False)),
    "accuracy_rejected": lambda rows: rate(rows, lambda r: r["correct"], lambda r: not r.get("accepted", False)),
    "wrong_caught": lambda rows: rate(rows, lambda r: not r.get("accepted", False), lambda r: not r["correct"]),
    "right_rejected": lambda rows: rate(rows, lambda r: not r.get("accepted", False), lambda r: r["correct"]),
    "accepted_definite_wrong": lambda rows: rate(rows, lambda r: not r["correct"],
                                                 lambda r: r.get("accepted", False) and r["verdict"] in ("Entailment", "Contradiction")),
    "evidence_hit_when_right": lambda rows: rate(rows, lambda r: r.get("has_hit", False),
                                                 lambda r: r["correct"] and r["gold"] in ("Entailment", "Contradiction")),
}


def bootstrap(rows, name, reps=4000, seed=7):
    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    docs = list(by_doc)
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        sample = [r for d in (rng.choice(docs) for _ in docs) for r in by_doc[d]]
        k, n = METRICS[name](sample)
        if n:
            vals.append(k / n)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def summarise(rows):
    s = {"pairs": len(rows), "contracts": len({r["doc"] for r in rows}),
         "unparsed": sum(1 for r in rows if not r["parsed"]),
         "invalid_verdict": sum(1 for r in rows if r["parsed"] and r["verdict"] == "Invalid"),
         "gold": {c: sum(1 for r in rows if r["gold"] == c) for c in CLASSES},
         "macro_f1": round(macro_f1(rows), 3),
         "confusion": {g: {v: sum(1 for r in rows if r["gold"] == g and r["verdict"] == v)
                           for v in CLASSES + ["Invalid"]} for g in CLASSES}}
    s["majority_baseline"] = round(max(s["gold"].values()) / len(rows), 3)
    for name, f in METRICS.items():
        k, n = f(rows)
        lo, hi = bootstrap(rows, name) if n else (float("nan"),) * 2
        clo, chi = cp(k, n)
        s[name] = {"k": k, "n": n, "rate": round(k / n, 3) if n else None,
                   "boot_ci": [round(lo, 3), round(hi, 3)], "exact_ci": [round(clo, 3), round(chi, 3)]}
    q = sum(r["quotes"] for r in rows)
    s["quotes"] = {"total": q, "verbatim": sum(r["verbatim"] for r in rows),
                   "requirement_echo": sum(r["echo"] for r in rows), "invented": sum(r["invented"] for r in rows)}
    hq = sum(r["verbatim"] for r in rows if r["gold"] in ("Entailment", "Contradiction"))
    s["quotes_on_gold_definite"] = {"verified": hq, "overlapping_gold_span": sum(r["hit_quotes"] for r in rows)}
    s["seconds_per_pair_mean"] = None
    return s


def fmt(label, s):
    L = [f"== {label}: {s['pairs']} pairs, {s['contracts']} contracts, unparsed {s['unparsed']}, invalid verdict {s['invalid_verdict']} ==",
         f"gold {s['gold']}  majority-class baseline {s['majority_baseline']}  macro-F1 {s['macro_f1']}"]
    for g, row in s["confusion"].items():
        L.append(f"  gold {g:13s} -> " + "  ".join(f"{v}:{c}" for v, c in row.items()))
    for name in METRICS:
        m = s[name]
        L.append(f"{name:26s} {m['k']:5d}/{m['n']:<5d} = {m['rate']}  boot95 {m['boot_ci']}  exact95 {m['exact_ci']}")
    L.append(f"quotes {s['quotes']}  on gold-definite pairs {s['quotes_on_gold_definite']}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern"); ap.add_argument("--data", required=True); ap.add_argument("--out")
    a = ap.parse_args()
    data = json.load(open(a.data, encoding="utf-8"))
    texts = {i: d["text"] for i, d in enumerate(data["documents"])}
    hyps = {k: v["hypothesis"] for k, v in data["labels"].items()}
    recs = []
    for f in sorted(glob.glob(a.pattern)):
        recs += json.load(open(f))
    secs = {}
    groups = {}
    for rec in recs:
        groups.setdefault((rec["model"], rec["prompt"]), []).append(rec)
    cache, result = {}, {}
    for (model, prompt), rs in sorted(groups.items()):
        rows = [evaluate(r, cache, texts, hyps) for r in rs]
        s = summarise(rows)
        s["seconds_per_pair_mean"] = round(sum(r["seconds"] for r in rs) / len(rs), 1)
        result[f"{model}|{prompt}"] = s
        print(fmt(f"{model} / {prompt}", s)); print()
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
