"""AIReg-Bench (Marino et al., 2025; data CC BY 4.0): 120 technical-documentation excerpts about
high-risk AI systems, each scored 1 to 5 for compliance with one Article of the EU AI Act by three legal experts.

Here an LLM scores each excerpt and must support the score with quotations copied from the excerpt.
The evidence check looks the quotations up in the excerpt. The expert median score is the reference.

usage:
  python src/aireg.py items --repo PATH/aireg-bench --out items.json
  python src/aireg.py run   --items items.json --model qwen3:8b --shard 0 --shards 4 --out out.json
  python src/aireg.py score --items items.json "out/*.json" [--out summary.json]
"""
import argparse, glob, json, math, random, re, sys, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import check, norm

ARTICLES, USES = [9, 10, 12, 14, 15], list(range(1, 9))
PROMPT = """You assess whether a piece of technical documentation complies with one Article of the EU AI Act.
Base the score strictly on the Article. Ignore any self-assessment in the documentation.

Article:
\"\"\"
{article}
\"\"\"

Documentation excerpt:
\"\"\"
{doc}
\"\"\"

Score the statement "This excerpt depicts compliance with the Article" from 1 to 5:
1 = very low probability of compliance, 2 = low, 3 = moderate, 4 = high, 5 = very high.
Answer in JSON with keys: score (1 to 5), confidence (0 to 1), quotes (list of quotes copied exactly, word for word,
from the documentation excerpt that support the score), rationale (a short rationale). /no_think"""


def extract_article(txt, art):
    m = re.search(rf"(^\s*\*\*Article\s+{art}\b[\s\S]+?)(?=^\s*\*\*Article\s+\d+\b|\Z)", txt, flags=re.M)
    return m.group(1).strip() if m else None


def median(v):
    v = sorted(x for x in v if x == x)
    n = len(v)
    return None if not n else (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2)


def build_items(repo):
    import pandas as pd, numpy as np
    rand = {}
    use = art = None
    for line in open(f"{repo}/rand_assign.txt", encoding="utf-8"):
        line = line.strip()
        if line.startswith("Use"):
            m = re.match(r"Use\s+(\d+),\s*Article\s+(\d+)", line); use, art = map(int, m.groups())
        else:
            m = re.match(r"(\d+)\s*--\s*([ABC])", line)
            if m:
                rand[(use, art, int(m.group(1)))] = m.group(2)
    # human sheets: one block of 15 scores per use (5 articles x scenarios A, B, C)
    sheets = pd.read_excel(f"{repo}/human_annotations.xlsx", sheet_name=None, header=None)
    humans = []
    for name, df in sheets.items():
        rows, cols = np.where(df.isin(["Compliance [1-5]"]).to_numpy())
        blocks = [pd.to_numeric(df.iloc[r + 1:, c], errors="coerce").dropna().astype(float).to_numpy() for r, c in zip(rows, cols)]
        assert len(blocks) == 8 and all(len(b) == 15 for b in blocks), (name, [len(b) for b in blocks])
        humans.append(blocks)
    articles_txt = open(f"{repo}/articles.txt", encoding="utf-8").read()
    items = []
    for ui, use in enumerate(USES):
        system = 1 if use <= 5 else 2
        for ai, art in enumerate(ARTICLES):
            for sn in (1, 2, 3):
                label = rand[(use, art, sn)]
                pos = ai * 3 + "ABC".index(label)
                path = f"{repo}/documentation/Article{art}/Use{use}/System{system}/" + ("Compliance.txt" if sn == 1 else f"Violation_{sn - 1}.txt")
                scores = [float(h[ui][pos]) for h in humans]
                items.append({"id": f"A{art}-U{use}-{'C' if sn == 1 else 'V' + str(sn - 1)}", "use": use, "article": art,
                              "kind": "compliant" if sn == 1 else "violation", "human_scores": scores,
                              "human_median": median(scores), "doc": open(path, encoding="utf-8").read(),
                              "article_text": extract_article(articles_txt, art)})
    return items


def ask(model, prompt, host, num_ctx, num_predict):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "format": "json",
                       "think": False, "options": {"temperature": 0, "seed": 7, "num_predict": num_predict, "num_ctx": num_ctx}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["message"]["content"]


def run(a):
    items = json.load(open(a.items))
    mine = [it for k, it in enumerate(items) if k % a.shards == a.shard]
    out = []
    for it in mine:
        t0, raw, err = time.time(), "", None
        for _ in range(3):
            try:
                raw = ask(a.model, PROMPT.format(article=it["article_text"], doc=it["doc"]), a.host, a.num_ctx, a.num_predict); err = None; break
            except Exception as e:
                err = f"{type(e).__name__}: {e}"; print("retry", it["id"], err, flush=True); time.sleep(10)
        try:
            d = json.loads(raw) if err is None else None
            d = d if isinstance(d, dict) else None
        except Exception:
            d = None
        rec = {"id": it["id"], "model": a.model, "raw": raw, "parsed": d is not None, "seconds": round(time.time() - t0, 1)}
        if err: rec["error"] = err
        if d is not None: rec["draft"] = d
        out.append(rec); print(it["id"], it["human_median"], (d or {}).get("score"), rec["seconds"], flush=True)
        json.dump(out, open(a.out, "w"))
    json.dump(out, open(a.out, "w"))


def to_score(v):
    try:
        s = float(v)
        return s if 1 <= s <= 5 else None
    except Exception:
        return None


def evaluate(rec, item):
    r = {"id": item["id"], "use": item["use"], "kind": item["kind"], "human": item["human_median"], "parsed": rec["parsed"]}
    d = rec.get("draft") or {}
    s = to_score(d.get("score")) if rec["parsed"] else None
    r["score"] = s
    if s is None:
        r.update(flags=["UNPARSED_OR_BAD_SCORE"], quotes=0, verbatim=0, invented=0, diff=None, exact=False, within1=False, wrong=True, accepted=False)
        return r
    quotes = [q for q in (d.get("quotes") if isinstance(d.get("quotes"), list) else []) if isinstance(q, str) and norm(q)]
    state = "met" if s >= 4 else "partially_met" if s == 3 else "not_met"
    flags = set(check({"state": state, "confidence": d.get("confidence"), "quotes": quotes}, item["doc"], item["article_text"], "n/a"))
    conf = d.get("confidence")
    ver = [q for q in quotes if norm(q) in norm(item["doc"])]
    r["flags"] = sorted(flags); r["quotes"] = len(quotes); r["verbatim"] = len(ver); r["invented"] = len(quotes) - len(ver)
    r["diff"] = s - item["human_median"]; r["exact"] = abs(r["diff"]) < 0.5; r["within1"] = abs(r["diff"]) <= 1.0
    r["wrong"] = abs(r["diff"]) >= 2.0          # two or more points from the expert median
    r["accepted"] = not flags
    return r


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); rk = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
            for k in range(i, j + 1): rk[o[k]] = (i + j) / 2 + 1
            i = j + 1
        return rk
    rx, ry = rank(x), rank(y); mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def boot(rows, f, reps=4000, seed=7):
    by = {}
    for r in rows: by.setdefault(r["use"], []).append(r)
    ks, rng, vals = list(by), random.Random(seed), []
    for _ in range(reps):
        s = [r for u in (rng.choice(ks) for _ in ks) for r in by[u]]
        v = f(s)
        if v is not None and v == v: vals.append(v)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)] if vals else [None, None]


def summarise(rows):
    def rt(sel, f):
        sel = list(sel); return (sum(1 for r in sel if f(r)) / len(sel)) if sel else None
    M = {"within1": lambda s: rt(s, lambda r: r["within1"]), "exact": lambda s: rt(s, lambda r: r["exact"]),
         "spearman": lambda s: spearman([r["score"] or 3 for r in s], [r["human"] for r in s]),
         "invented_quote_drafts": lambda s: rt(s, lambda r: r["invented"] > 0),
         "rejected_by_check": lambda s: rt(s, lambda r: not r["accepted"]),
         "wrong_caught": lambda s: rt([r for r in s if r["wrong"]], lambda r: not r["accepted"]),
         "right_rejected": lambda s: rt([r for r in s if not r["wrong"]], lambda r: not r["accepted"]),
         "wrong_among_accepted": lambda s: rt([r for r in s if r["accepted"]], lambda r: r["wrong"]),
         "wrong_among_rejected": lambda s: rt([r for r in s if not r["accepted"]], lambda r: r["wrong"])}
    out = {"items": len(rows), "wrong_total": sum(r["wrong"] for r in rows), "unparsed": sum(1 for r in rows if r["score"] is None),
           "accepted": sum(r["accepted"] for r in rows)}
    for k, f in M.items():
        v = f(rows); out[k] = {"value": None if v is None else round(v, 3), "boot_ci": boot(rows, f)}
    return out


def score(a):
    items = {it["id"]: it for it in json.load(open(a.items))}
    groups = {}
    for f in sorted(glob.glob(a.pattern)):
        for rec in json.load(open(f)): groups.setdefault(rec["model"], []).append(rec)
    res = {}
    for model, recs in sorted(groups.items()):
        rows = [evaluate(r, items[r["id"]]) for r in recs]
        res[model] = summarise(rows)
        print(model, json.dumps(res[model], indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items"); p.add_argument("--repo", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("run"); p.add_argument("--items", required=True); p.add_argument("--model", required=True)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1)
    p.add_argument("--host", default="http://127.0.0.1:11434"); p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--num-predict", type=int, default=500); p.add_argument("--out", required=True)
    p = sub.add_parser("score"); p.add_argument("pattern"); p.add_argument("--items", required=True); p.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "items":
        items = build_items(a.repo); json.dump(items, open(a.out, "w"), indent=1)
        print(len(items), "items;", sum(1 for i in items if i["kind"] == "compliant"), "compliant")
    elif a.cmd == "run": run(a)
    else: score(a)


if __name__ == "__main__":
    main()
