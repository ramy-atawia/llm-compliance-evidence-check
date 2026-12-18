"""Two Paper B tasks built from public NIST material, with the evidence check.

change (use case 5, regulatory change impact analysis): for every SP 800-53 control present in both Rev. 4 and Rev. 5,
  the LLM reads the old and new text and says i) whether the change is more than editorial (NIST's Y/N), and ii) which
  of eight change types apply (NIST's "Changed Elements"), quoting the changed wording. Labels: NIST SP 800-53 Rev. 4 to
  Rev. 5 comparison workbook (authored by MITRE for ODNI, published by NIST). Texts: NIST OSCAL catalogues (public domain).
map (use case 1, policy-to-control mapping): for every NIST CSF 1.1 subcategory, the LLM picks the SP 800-53 Rev. 5
  controls that implement it from 20 candidates found by BM25, quoting each chosen control. Labels: NIST's CSF to
  SP 800-53 Rev. 5 mapping (public domain).

Third-party files are read from paths given on the command line; nothing is downloaded here.
usage:
  python src/nist_tasks.py build-change --workbook cmp.xlsx --oscal DIR --out change_items.json
  python src/nist_tasks.py build-map --mapping csf.xlsx --oscal DIR --out map_items.json
  python src/nist_tasks.py run --task change|map --items X.json --model M --shard i --shards n --out o.json
  python src/nist_tasks.py score --task change|map --items X.json "out/*.json" [--out s.json]
"""
import argparse, glob, json, math, random, re, sys, time, urllib.request
from collections import Counter
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import norm

TYPES = ["Changes title", "Changes control text", "Adds control text", "Adds parameter", "Changes parameter",
         "Removes parameter", "Adds discussion", "Changes discussion"]


# ---------- OSCAL ----------
def oscal_id(cid):
    """ac-2.1 -> AC-2(1); ac-2 -> AC-2"""
    m = re.fullmatch(r"([a-z]{2})-(\d+)(?:\.(\d+))?", cid)
    if not m:
        return cid.upper()
    return f"{m.group(1).upper()}-{int(m.group(2))}" + (f"({int(m.group(3))})" if m.group(3) else "")


def render_param(p):
    if "select" in p:
        s = p["select"]; how = s.get("how-many", "one")
        return f"[Selection ({how.replace('-', ' ')}): " + "; ".join(str(c) for c in s.get("choice", [])) + "]"
    return f"[Assignment: {p.get('label', p.get('id'))}]"


def prose(part, params, depth=0):
    out = []
    lab = next((x["value"] for x in part.get("props", []) if x.get("name") == "label"), "")
    if part.get("prose"):
        t = re.sub(r"\{\{\s*insert:\s*param,\s*([^}\s]+)\s*\}\}", lambda m: params.get(m.group(1), "[Assignment]"), part["prose"])
        out.append(("  " * depth) + (lab + " " if lab else "") + t)
    for sp in part.get("parts", []):
        out.extend(prose(sp, params, depth + 1))
    return out


def load_catalog(path):
    cat = json.load(open(path))["catalog"]
    res = {}

    def walk(ctl, parent_title=None):
        params = {}
        for p in ctl.get("params", []):
            params[p["id"]] = render_param(p)
        status = next((x["value"] for x in ctl.get("props", []) if x.get("name") == "status"), "")
        title = ctl["title"] if not parent_title else f"{parent_title} | {ctl['title']}"
        parts = {p["name"]: p for p in ctl.get("parts", [])}
        st = "\n".join(prose(parts["statement"], params)) if "statement" in parts else ""
        gd = "\n".join(prose(parts["guidance"], params)) if "guidance" in parts else ""
        res[oscal_id(ctl["id"])] = {"title": title, "statement": st, "discussion": gd, "withdrawn": status == "withdrawn"}
        for sub in ctl.get("controls", []):
            sub_params = dict(params)
            walk(sub, ctl["title"] if not parent_title else parent_title)
    for g in cat["groups"]:
        for c in g.get("controls", []):
            walk(c)
    return res


# ---------- builders ----------
def build_change(a):
    import openpyxl
    r4 = load_catalog(f"{a.oscal}/rev4/json/NIST_SP-800-53_rev4_catalog.json")
    r5 = load_catalog(f"{a.oscal}/rev5/json/NIST_SP-800-53_rev5_catalog.json")
    ws = openpyxl.load_workbook(a.workbook, read_only=True, data_only=True)["Rev4 Rev5 Compared"]
    items, skipped = [], Counter()
    for row in ws.iter_rows(min_row=3, values_only=True):
        cid = (row[0] or "").strip()
        if not re.fullmatch(r"[A-Z]{2}-\d+(\(\d+\))?", cid):
            continue
        sig = (row[6] or "").strip().upper()[:1]
        elems = [e.strip() for e in str(row[7] or "").split("\n") if e.strip()]
        if any(e in ("New base control", "New control enhancement", "Withdrawn") for e in elems):
            skipped["new_or_withdrawn"] += 1; continue
        if (cid not in r4 or cid not in r5 or r4[cid]["withdrawn"] or r5[cid]["withdrawn"]
                or not r4[cid]["statement"].strip() or not r5[cid]["statement"].strip()):
            skipped["not_in_both"] += 1; continue
        if sig not in ("Y", "N"):
            skipped["no_label"] += 1; continue
        types = [t for t in TYPES if t in elems]
        items.append({"id": cid, "significant": sig == "Y", "types": types, "old": r4[cid], "new": r5[cid]})
    json.dump(items, open(a.out, "w"))
    print(len(items), "items;", dict(skipped), "| significant:", sum(i["significant"] for i in items),
          "| type counts:", dict(Counter(t for i in items for t in i["types"])))


def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]; self.avg = sum(self.len) / len(self.len)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs); self.idf = {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, q, k):
        qs = tokenize(q); sc = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in qs:
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            sc.append(s)
        return sorted(range(len(sc)), key=lambda i: -sc[i])[:k]


STOP_Q = set("the a an and or of to for in on is are be with by as within organization organizational".split())


def build_map(a):
    import openpyxl
    r5 = load_catalog(f"{a.oscal}/rev5/json/NIST_SP-800-53_rev5_catalog.json")
    ids = [c for c, v in r5.items() if not v["withdrawn"] and "(" not in c]  # NIST maps CSF only to base controls
    json.dump([{"id": c, "title": r5[c]["title"], "statement": r5[c]["statement"][:700], "discussion": r5[c]["discussion"][:600]} for c in ids],
              open(a.out.replace(".json", "_catalog.json"), "w"))
    bm = BM25([f"{r5[c]['title']} {r5[c]['statement']}" for c in ids])
    ws = openpyxl.load_workbook(a.mapping, read_only=True, data_only=True)["CSF to SP 800-53r5"]
    items, miss = [], 0
    for row in ws.iter_rows(min_row=3, values_only=True):
        sub, ctl = (row[2] or "").strip(), (row[3] or "")
        m = re.match(r"([A-Z]{2}\.[A-Z]{2}-\d+):\s*(.+)", sub, re.S)
        if not m:
            continue
        gold = sorted({g.strip() for g in re.findall(r"[A-Z]{2}-\d+(?:\(\d+\))?", str(ctl))})
        gold = [g for g in gold if g in r5]
        if not gold:
            miss += 1; continue
        cand = [ids[i] for i in bm.top(m.group(2), a.k)]
        items.append({"id": m.group(1), "text": m.group(2).strip(), "gold": gold,
                      "candidates": [{"id": c, "title": r5[c]["title"], "statement": r5[c]["statement"][:700]} for c in cand]})
    json.dump(items, open(a.out, "w"))
    rec = sum(len(set(i["gold"]) & {c["id"] for c in i["candidates"]}) for i in items) / sum(len(i["gold"]) for i in items)
    print(len(items), "subcategories;", miss, "without a mapped control; mean gold", round(sum(len(i['gold']) for i in items) / len(items), 2),
          "| BM25 recall@%d" % a.k, round(rec, 4))


# ---------- LLM ----------
CHANGE_PROMPT = """You compare two versions of a security control from NIST SP 800-53 (Rev. 4, old; Rev. 5, new).
Answer in JSON: {{"significant": true|false, "types": [...], "quotes": ["..."], "rationale": "..."}}.
"significant" is true when the change is more than editorial or administrative, i.e. it could change how the control is
implemented or tested. "types" lists every change type that applies, from exactly these names:
%s.
"quotes" copies, word for word, the old or new wording that changed (at least one quote for each type you list).
Discussion means the supplemental guidance. Parameters are the bracketed [Assignment: ...] or [Selection ...] parts.

OLD (Rev. 4)
Title: {ot}
Control: {os}
Discussion: {od}

NEW (Rev. 5)
Title: {nt}
Control: {ns}
Discussion: {nd}
/no_think""" % "; ".join(TYPES)

MAP_PROMPT = """A NIST Cybersecurity Framework outcome must be implemented by security controls from NIST SP 800-53 Rev. 5.
Outcome {sid}: {text}

Candidate controls:
{cands}

Pick every candidate control that directly helps achieve this outcome (usually 1 to 5). For each, copy word for word a
short phrase from that control's text that shows why. Answer in JSON:
{{"controls": [{{"id": "XX-n", "quote": "..."}}]}}
/no_think"""


def ask(host, model, prompt, n=1200):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "format": "json",
                       "think": False, "options": {"temperature": 0, "seed": 7, "num_predict": n, "num_ctx": 8192}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["message"]["content"]


def clip(s, n):
    return s if len(s) <= n else s[:n] + " ..."


def make_prompt(task, it):
    if task == "change":
        o, n = it["old"], it["new"]
        return CHANGE_PROMPT.format(ot=o["title"], os=clip(o["statement"], 2500), od=clip(o["discussion"], 2500),
                                    nt=n["title"], ns=clip(n["statement"], 2500), nd=clip(n["discussion"], 2500))
    c = "\n".join(f"{x['id']} {x['title']}: {x['statement']}" for x in it["candidates"])
    return MAP_PROMPT.format(sid=it["id"], text=it["text"], cands=c)


def embed(host, model, texts):
    out = []
    for i in range(0, len(texts), 32):
        body = json.dumps({"model": model, "input": texts[i:i + 32]}).encode()
        req = urllib.request.Request(f"{host}/api/embed", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out.extend(json.load(r)["embeddings"])
    return out


def dense_candidates(a, items, k):
    """Replace BM25 candidates by the k nearest base controls under an Ollama embedding model."""
    cat = json.load(open(a.items.replace(".json", "_catalog.json")))
    dv = embed(a.host, a.embed, [f"search_document: {c['title']}. {c['statement']} {c['discussion']}" for c in cat])
    unit = lambda v: [x / (math.sqrt(sum(y * y for y in v)) or 1) for x in v]
    dv = [unit(v) for v in dv]
    qv = [unit(v) for v in embed(a.host, a.embed, [f"search_query: {it['text']}" for it in items])]
    for it, q in zip(items, qv):
        sc = [sum(x * y for x, y in zip(q, d)) for d in dv]
        top = sorted(range(len(cat)), key=lambda i: -sc[i])[:k]
        it["candidates"] = [{"id": cat[i]["id"], "title": cat[i]["title"], "statement": cat[i]["statement"]} for i in top]


def run(a):
    items = json.load(open(a.items))
    mine = [it for k, it in enumerate(items) if k % a.shards == a.shard]
    if a.task == "map" and a.embed:
        dense_candidates(a, mine, a.k)
    out = []
    for it in mine:
        t0, raw, err = time.time(), "", None
        for _ in range(3):
            try:
                raw = ask(a.host, a.model, make_prompt(a.task, it)); err = None; break
            except Exception as e:
                err = str(e); time.sleep(10)
        try:
            d = json.loads(raw) if not err else None
        except Exception:
            d = None
        out.append({"id": it["id"], "model": a.model, "candidates": it.get("candidates") if a.task == "map" else None, "raw": raw[:4000], "parsed": isinstance(d, dict), "answer": d if isinstance(d, dict) else None,
                    "seconds": round(time.time() - t0, 1)})
        print(it["id"], round(time.time() - t0, 1), flush=True)
    json.dump(out, open(a.out, "w"))


# ---------- scoring ----------
def boot_ci(units, stat, reps=2000, seed=7):
    rng, vals = random.Random(seed), []
    for _ in range(reps):
        s = [rng.choice(units) for _ in units]
        v = stat(s)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 4), round(vals[int(.975 * len(vals)) - 1], 4)] if vals else None


def quote_ok(q, *texts):
    return bool(q and q.strip()) and any(norm(q) in norm(t) for t in texts)


def score_change(items, recs):
    rows = []
    for r in recs:
        it = items[r["id"]]; a = r["answer"] or {}
        sig = a.get("significant"); sig = sig if isinstance(sig, bool) else None
        types = [t for t in (a.get("types") or []) if t in TYPES] if isinstance(a.get("types"), list) else []
        quotes = [q for q in (a.get("quotes") or []) if isinstance(q, str)] if isinstance(a.get("quotes"), list) else []
        o, n = it["old"], it["new"]
        alltext = [o["title"], o["statement"], o["discussion"], n["title"], n["statement"], n["discussion"]]
        bad = [q for q in quotes if not quote_ok(q, *alltext)]
        accepted = sig is not None and bool(quotes) and not bad
        rows.append({"id": r["id"], "gold_sig": it["significant"], "sig": sig, "gold_types": it["types"], "types": types,
                     "n_quotes": len(quotes), "invented": bool(bad), "accepted": accepted})

    def acc(rs):
        rs = [x for x in rs if x["sig"] is not None]
        return sum(x["sig"] == x["gold_sig"] for x in rs) / len(rs) if rs else None

    def type_f1(rs):
        out = {}
        for t in TYPES:
            tp = sum(t in x["types"] and t in x["gold_types"] for x in rs); fp = sum(t in x["types"] and t not in x["gold_types"] for x in rs)
            fn = sum(t not in x["types"] and t in x["gold_types"] for x in rs)
            out[t] = round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else None
        v = [x for x in out.values() if x is not None]
        return out, round(sum(v) / len(v), 4)

    def bal(rs):
        rs = [x for x in rs if x["sig"] is not None]
        pos = [x for x in rs if x["gold_sig"]]; neg = [x for x in rs if not x["gold_sig"]]
        if not pos or not neg:
            return None
        return (sum(x["sig"] for x in pos) / len(pos) + sum(not x["sig"] for x in neg) / len(neg)) / 2

    by_t, macro = type_f1(rows)
    acc_rows = [x for x in rows if x["accepted"]]; rej = [x for x in rows if not x["accepted"] and x["sig"] is not None]
    wrong = [x for x in rows if x["sig"] is not None and x["sig"] != x["gold_sig"]]
    return {"items": len(rows), "unparsed": sum(x["sig"] is None for x in rows),
            "majority_baseline": round(max(sum(x["gold_sig"] for x in rows), sum(not x["gold_sig"] for x in rows)) / len(rows), 4),
            "significance_accuracy": round(acc(rows), 4), "accuracy_ci": boot_ci(rows, acc), "balanced_accuracy": round(bal(rows), 4),
            "types_macro_f1": macro, "types_f1": by_t,
            "invented_quote_rate": round(sum(x["invented"] for x in rows) / len(rows), 4),
            "rejected_rate": round(1 - len(acc_rows) / len(rows), 4),
            "accuracy_accepted": round(acc(acc_rows), 4) if acc_rows else None, "accuracy_rejected": round(acc(rej), 4) if rej else None,
            "wrong_caught": round(sum(not x["accepted"] for x in wrong) / len(wrong), 4) if wrong else None}


def score_map(items, recs):
    rows = []
    for r in recs:
        it = dict(items[r["id"]]); a = r["answer"] or {}
        if r.get("candidates"):
            it["candidates"] = r["candidates"]
        cands = {c["id"]: c for c in it["candidates"]}
        picks = a.get("controls") if isinstance(a.get("controls"), list) else []
        sel, sel_checked, invented = [], [], 0
        for p in picks:
            if not isinstance(p, dict) or p.get("id") not in cands:
                continue
            cid = p["id"]; c = cands[cid]
            if cid in sel:
                continue
            sel.append(cid)
            if quote_ok(p.get("quote") if isinstance(p.get("quote"), str) else "", c["title"], c["statement"]):
                sel_checked.append(cid)
            else:
                invented += 1
        rows.append({"id": r["id"], "gold": set(it["gold"]), "sel": set(sel), "chk": set(sel_checked), "invented": invented,
                     "bm25": [c["id"] for c in it["candidates"]], "parsed": r["parsed"]})

    def prf(rs, key, k=None):
        tp = fp = fn = 0
        for x in rs:
            s = set(x["bm25"][:k]) if key == "bm25" else x[key]
            tp += len(s & x["gold"]); fp += len(s - x["gold"]); fn += len(x["gold"] - s)
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}

    f1 = lambda key, k=None: (lambda rs: prf(rs, key, k)["f1"])
    nsel = sum(len(x["sel"]) for x in rows)
    return {"subcategories": len(rows), "unparsed": sum(not x["parsed"] for x in rows),
            "candidate_recall_ceiling": prf(rows, "bm25", None)["recall"],
            "bm25_top1": prf(rows, "bm25", 1), "bm25_top3": prf(rows, "bm25", 3), "bm25_top5": prf(rows, "bm25", 5),
            "llm": {**prf(rows, "sel"), "f1_ci": boot_ci(rows, f1("sel"))},
            "llm_checked": {**prf(rows, "chk"), "f1_ci": boot_ci(rows, f1("chk"))},
            "selections": nsel, "invented_quote_rate": round(sum(x["invented"] for x in rows) / nsel, 4) if nsel else None}


def score(a):
    items = {it["id"]: it for it in json.load(open(a.items))}
    recs = [r for f in sorted(glob.glob(a.recs)) for r in json.load(open(f))]
    out = (score_change if a.task == "change" else score_map)(items, recs)
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-change"); b.add_argument("--workbook", required=True); b.add_argument("--oscal", required=True); b.add_argument("--out", required=True)
    m = sub.add_parser("build-map"); m.add_argument("--mapping", required=True); m.add_argument("--oscal", required=True)
    m.add_argument("--k", type=int, default=20); m.add_argument("--out", required=True)
    r = sub.add_parser("run"); r.add_argument("--task", choices=["change", "map"], required=True); r.add_argument("--items", required=True)
    r.add_argument("--model", default="qwen3:8b"); r.add_argument("--shard", type=int, default=0); r.add_argument("--shards", type=int, default=1)
    r.add_argument("--host", default="http://localhost:11434"); r.add_argument("--out", required=True)
    r.add_argument("--embed", default=""); r.add_argument("--k", type=int, default=20)
    s = sub.add_parser("score"); s.add_argument("--task", choices=["change", "map"], required=True); s.add_argument("--items", required=True)
    s.add_argument("recs"); s.add_argument("--out")
    a = ap.parse_args()
    {"build-change": build_change, "build-map": build_map, "run": run, "score": score}[a.cmd](a)
