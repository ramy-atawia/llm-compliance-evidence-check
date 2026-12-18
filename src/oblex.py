"""Obligation extraction on the public OblEx26 test split (Moore et al., NLLP 2026), with the evidence check.

Task: the LLM reads one page of an anti-money-laundering law and lists every obligation with its parts
(holder, type, antecedent, consequent, beneficiary), each part copied from the page. We score the parts against the
expert annotation and run the evidence check on every part (a part that is not on the page is invented).

usage: python src/oblex.py run --data test.jsonl --model qwen3:8b --prompt plain|strict --shard 0 --shards 8 --out out.json
       python src/oblex.py score "out/*.json" --data test.jsonl [--out summary.json]
"""
import argparse, glob, json, random, re, sys, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import norm

FIELDS = {"holder": "HOLDER", "type": "TYPE", "antecedent": "ANTECEDENT", "consequent": "CONSEQUENT", "beneficiary": "BENEFICIARY"}
CATS = list(FIELDS.values())
HEAD = """Read one page of a law or regulation on anti-money laundering. List every obligation, prohibition and permission on it.
For each one return these parts, each copied word for word from the page, or "" when the page has none:
holder (who must or may act), type (the word such as shall, must, shall not, may), antecedent (the condition, if any),
consequent (what must, must not or may be done), beneficiary (who the duty is owed to, if stated).
Answer in JSON: {"obligations": [{"holder": "", "type": "", "antecedent": "", "consequent": "", "beneficiary": ""}]}."""
TAILS = {"plain": "",
         "strict": "\nUse only the page. Copy each part exactly as written; do not paraphrase or add words. "
                   "If the page contains no obligation, return {\"obligations\": []}."}


def load(path):
    pages = []
    for line in open(path):
        r = json.loads(line)
        gold = {}
        for o in r["obligations"]:
            gold.setdefault(o["id"], []).append((o["category"], o["text"]))
        pages.append({"doc": r["document_name"], "page": r["page_index"], "text": r["text"], "gold": gold})
    return pages


def ask(host, model, prompt):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "format": "json",
                       "think": False, "options": {"temperature": 0, "seed": 7, "num_predict": 2500, "num_ctx": 8192}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["message"]["content"]


def parse(raw):
    try:
        d = json.loads(raw)
    except Exception:
        return None
    obs = d.get("obligations") if isinstance(d, dict) else None
    if not isinstance(obs, list):
        return None
    out = []
    for o in obs:
        if isinstance(o, dict):
            out.append({k: (o.get(k) if isinstance(o.get(k), str) else "") for k in FIELDS})
    return out


def invented(parts, page_text):
    """Parts of one predicted obligation that do not occur on the page (case, spacing and punctuation ignored)."""
    t = norm(page_text)
    return [k for k, v in parts.items() if v.strip() and norm(v) not in t]


def run(a):
    pages = load(a.data)
    mine = [p for i, p in enumerate(pages) if i % a.shards == a.shard]
    out = []
    for p in mine:
        t0, raw, err = time.time(), "", None
        for _ in range(3):
            try:
                raw = ask(a.host, a.model, f"{HEAD}{TAILS[a.prompt]}\n\nPage:\n{p['text']}\n/no_think"); err = None; break
            except Exception as e:
                err = str(e); time.sleep(10)
        obs = parse(raw) if not err else None
        out.append({"doc": p["doc"], "page": p["page"], "model": a.model, "prompt": a.prompt, "parsed": obs is not None,
                    "obligations": obs or [], "seconds": round(time.time() - t0, 1)})
        print(p["doc"][:40], p["page"], len(obs or []), flush=True)
    json.dump(out, open(a.out, "w"))


def toks(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def overlap_f1(a, b):
    ta, tb = toks(a), toks(b)
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def match(pred, gold, loose):
    """One-to-one matching of predicted to gold strings; exact normalised equality, or token F1 >= 0.5 when loose."""
    used, hits = set(), 0
    for s in pred:
        best, bj = 0.0, None
        for j, g in enumerate(gold):
            if j in used:
                continue
            f = 1.0 if norm(s) == norm(g) else (overlap_f1(s, g) if loose else 0.0)
            if f > best and (f == 1.0 or (loose and f >= 0.5)):
                best, bj = f, j
        if bj is not None:
            used.add(bj); hits += 1
    return hits


def page_counts(page, obs, loose, keep=None):
    """Per category: (hits, predicted, gold) for one page. keep(ob) filters predicted obligations."""
    res = {}
    for field, cat in FIELDS.items():
        pred = [o[field] for o in obs if o[field].strip() and (keep is None or keep(o))]
        gold = [t for g in page["gold"].values() for c, t in g if c == cat]
        res[cat] = (match(pred, gold, loose), len(pred), len(gold))
    return res


def f1(h, p, g):
    pr, rc = (h / p if p else 0.0), (h / g if g else 0.0)
    return (2 * pr * rc / (pr + rc)) if pr + rc else 0.0


def agg(rows, loose, checked):
    tot = {c: [0, 0, 0] for c in CATS}
    for page, rec in rows:
        keep = (lambda o: not invented(o, page["text"])) if checked else None
        for c, (h, p, g) in page_counts(page, rec["obligations"], loose, keep).items():
            for i, v in enumerate((h, p, g)):
                tot[c][i] += v
    H, P, G = (sum(v[i] for v in tot.values()) for i in range(3))
    return {"micro": {"precision": round(H / P, 4) if P else 0.0, "recall": round(H / G, 4) if G else 0.0, "f1": round(f1(H, P, G), 4)},
            "by_category": {c: round(f1(*v), 4) for c, v in tot.items()}}


def boot(rows, loose, checked, reps=2000, seed=7):
    """Bootstrap over documents. Per-page counts are additive, so each page is matched once."""
    per = {}
    for pg, rec in rows:
        keep = (lambda o, t=pg["text"]: not invented(o, t)) if checked else None
        c = page_counts(pg, rec["obligations"], loose, keep)
        h, p, g = (sum(v[i] for v in c.values()) for i in range(3))
        d = per.setdefault(pg["doc"], [0, 0, 0])
        d[0] += h; d[1] += p; d[2] += g
    docs, rng, vals = list(per), random.Random(seed), []
    for _ in range(reps):
        H = P = G = 0
        for d in (rng.choice(docs) for _ in docs):
            H += per[d][0]; P += per[d][1]; G += per[d][2]
        vals.append(f1(H, P, G))
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 4), round(vals[int(.975 * len(vals)) - 1], 4)]


def score(a):
    pages = {(p["doc"], p["page"]): p for p in load(a.data)}
    recs = [r for f in sorted(glob.glob(a.recs)) for r in json.load(open(f))]
    rows = [(pages[(r["doc"], r["page"])], r) for r in recs]
    n_ob = sum(len(r["obligations"]) for _, r in rows)
    inv = sum(1 for pg, r in rows for o in r["obligations"] if invented(o, pg["text"]))
    out = {"pages": len(rows), "unparsed_pages": sum(1 for _, r in rows if not r["parsed"]), "predicted_obligations": n_ob,
           "obligations_with_invented_part": inv, "invented_rate": round(inv / n_ob, 4) if n_ob else None,
           "gold_obligations": sum(len(p["gold"]) for p, _ in rows)}
    for name, loose in (("exact", False), ("loose", True)):
        for tag, checked in (("all", False), ("checked", True)):
            out[f"{name}_{tag}"] = {**agg(rows, loose, checked), "f1_boot_ci": boot(rows, loose, checked)}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--data", required=True); r.add_argument("--model", default="qwen3:8b")
    r.add_argument("--prompt", choices=list(TAILS), default="plain"); r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1); r.add_argument("--host", default="http://localhost:11434"); r.add_argument("--out", required=True)
    s = sub.add_parser("score"); s.add_argument("recs"); s.add_argument("--data", required=True); s.add_argument("--out")
    a = ap.parse_args(); {"run": run, "score": score}[a.cmd](a)
