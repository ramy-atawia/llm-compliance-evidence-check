"""Follow-up runs on existing ContractNLI drafts.

phase judge : for every draft, i) a *support check* that sees only the verified quotes and the
              statement, and ii) a *reviewer LLM* that sees the whole contract, the statement and the draft.
              Neither sees the human label.
phase revise: for every draft that the evidence check rejects (or that is not valid JSON), tell the
              model why and ask again, up to --rounds times. The last answer replaces the draft.

usage: python src/cnli_followup.py --phase judge|revise --data test.json --drafts DIR_OF_SHARDS \
           --model qwen3:8b --shard 0 --shards 8 --out out.json
"""
import argparse, glob, json, sys, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run_cnli import HEAD, TAILS, norm_verdict, parse
from score_cnli import evaluate, norm_index
from evidence_check import norm

REVIEW = """You review the answer of another model. Read the contract, the statement and the answer.
Contract:
\"\"\"
{text}
\"\"\"

Statement: {hyp}

The model answered: verdict = {verdict}, quotes = {quotes}, rationale = {rationale}.
Verdict meanings: entailment = the contract says the statement is true; contradiction = the contract says it is false;
not_mentioned = the contract does not address it.
Is the verdict correct? Answer in JSON with keys: correct (true or false), reason (one sentence). /no_think"""

SUPPORT = """Statement: {hyp}

Quotes from a contract:
{quotes}

Claimed relation: {relation}.
Do these quotes, taken alone, show that the contract {relation_text}? Answer in JSON with keys:
supports (true or false), reason (one sentence). /no_think"""

REL = {"Entailment": ("entailment", "says the statement is true"),
       "Contradiction": ("contradiction", "says the statement is false")}


def chat(model, messages, host, num_ctx, num_predict):
    body = json.dumps({"model": model, "messages": messages, "stream": False, "format": "json", "think": False,
                       "options": {"temperature": 0, "seed": 7, "num_predict": num_predict, "num_ctx": num_ctx}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["message"]["content"]


def safe_chat(*a):
    err = None
    for _ in range(3):
        try:
            return chat(*a), None
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print("retry", err, flush=True)
            time.sleep(10)
    return "", err


def as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def load_drafts(path):
    recs = []
    for f in sorted(glob.glob(path + "/[0-9]*.json")):
        recs += json.load(open(f))
    return recs


def my_docs(recs, shard, shards):
    docs = sorted({r["doc_index"] for r in recs})
    return {d for k, d in enumerate(docs) if k % shards == shard}


def feedback(flags, quotes_bad):
    parts = []
    if "UNPARSED" in flags:
        parts.append("Your answer was not valid JSON with the requested keys.")
    if "INVALID_VERDICT" in flags:
        parts.append("The verdict must be one of entailment, contradiction, not_mentioned.")
    if quotes_bad:
        parts.append("These quotes do not occur in the contract, word for word: " + json.dumps(quotes_bad) + ".")
    if "UNSUPPORTED_MET" in flags or "OVERCONFIDENT" in flags:
        parts.append("A verdict of entailment or contradiction needs at least one quote copied word for word from the contract.")
    parts.append("Answer again in the same JSON format. Copy quotes exactly from the contract. "
                 "If you cannot find text that supports the verdict, use not_mentioned and an empty list of quotes. /no_think")
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["judge", "revise"])
    ap.add_argument("--data", required=True); ap.add_argument("--drafts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--num-ctx", type=int, default=16384); ap.add_argument("--num-predict", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.load(open(a.data, encoding="utf-8"))
    texts = [d["text"] for d in data["documents"]]
    hyps = {k: v["hypothesis"] for k, v in data["labels"].items()}
    recs = load_drafts(a.drafts)
    mine = my_docs(recs, a.shard, a.shards)
    recs = sorted([r for r in recs if r["doc_index"] in mine], key=lambda r: (r["doc_index"], r["key"]))
    cache, out = {}, []
    for rec in recs:
        t0 = time.time()
        text, hyp = texts[rec["doc_index"]], hyps[rec["key"]]
        if a.phase == "judge":
            o = {k: rec[k] for k in ("doc", "doc_index", "key", "gold", "verdict") if k in rec}
            o["parsed"] = rec["parsed"]
            if rec["parsed"]:
                d = rec["draft"]
                ev = evaluate(rec, cache, texts, hyps)
                ntext, _ = cache[rec["doc_index"]]
                quotes = [q for q in (d.get("quotes") if isinstance(d.get("quotes"), list) else [])
                          if isinstance(q, str) and norm(q)]
                # reviewer LLM: whole contract first so the server reuses its cache
                raw, err = safe_chat(a.model, [{"role": "user", "content": REVIEW.format(
                    text=text, hyp=hyp, verdict=rec["verdict"], quotes=json.dumps(quotes),
                    rationale=json.dumps(d.get("rationale", "")))}], a.host, a.num_ctx, a.num_predict)
                p = parse(raw) if err is None else None
                o["review"] = as_bool(p.get("correct")) if p else None
                o["review_raw"] = raw
                # support check: verified quotes only, for definite verdicts
                verified = [q for q in quotes if norm(q) in ntext]
                if rec["verdict"] in REL and verified:
                    rel, rel_text = REL[rec["verdict"]]
                    raw2, err2 = safe_chat(a.model, [{"role": "user", "content": SUPPORT.format(
                        hyp=hyp, quotes="\n".join(f"- {q}" for q in verified), relation=rel, relation_text=rel_text)}],
                        a.host, 2048, a.num_predict)
                    p2 = parse(raw2) if err2 is None else None
                    o["support"] = as_bool(p2.get("supports")) if p2 else None
                    o["support_raw"] = raw2
                o["flags"] = ev["flags"]
            o["seconds"] = round(time.time() - t0, 1)
            out.append(o)
        else:
            new = dict(rec)
            new["revisions"] = []
            ev = evaluate(new, cache, texts, hyps)
            msgs = [{"role": "user", "content": HEAD.format(text=text) + TAILS[rec["prompt"]].format(hyp=hyp)}]
            rnd = 0
            while ev["flags"] and rnd < a.rounds:
                rnd += 1
                ntext, _ = cache.get(rec["doc_index"], norm_index(text))
                prev = new.get("draft") or {}
                bad = [q for q in (prev.get("quotes") if isinstance(prev.get("quotes"), list) else [])
                       if isinstance(q, str) and norm(q) and norm(q) not in ntext]
                msgs += [{"role": "assistant", "content": new.get("raw", "")},
                         {"role": "user", "content": feedback(ev["flags"], bad)}]
                raw, err = safe_chat(a.model, msgs, a.host, a.num_ctx, a.num_predict)
                d = parse(raw) if err is None else None
                new["raw"], new["parsed"] = raw, d is not None
                new.pop("draft", None); new.pop("verdict", None)
                if d is not None:
                    new["draft"], new["verdict"] = d, norm_verdict(d.get("verdict"))
                new["revisions"].append({"round": rnd, "flags_before": ev["flags"], "error": err})
                ev = evaluate(new, cache, texts, hyps)
            new["rounds_used"] = rnd
            new["seconds"] = round(time.time() - t0, 1)
            out.append(new)
        print(rec["doc"], rec["key"], rec.get("verdict"), round(time.time() - t0, 1), flush=True)
        json.dump(out, open(a.out, "w"))
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    sys.exit(main())
