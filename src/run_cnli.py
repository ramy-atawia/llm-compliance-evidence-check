"""Ask a local Ollama model to judge ContractNLI hypotheses and keep its quotations.

ContractNLI (Koreeda and Manning, 2021, CC BY 4.0): each contract is paired with
17 fixed hypotheses. Gold answer per pair: Entailment, Contradiction or
NotMentioned, plus the evidence spans in the contract.

The contract comes first in the prompt and the hypothesis last, so the server can
reuse its cached prefix for the 17 questions about one contract.

usage: python src/run_cnli.py --data DIR/contract-nli/test.json --model qwen3:4b \
           --prompt plain --docs 48 --shard 0 --shards 8 --out out.json
"""
import argparse, json, random, sys, time, urllib.request

HEAD = """You read a contract and decide whether it supports a statement.
Contract:
\"\"\"
{text}
\"\"\"
"""
TAIL_PLAIN = """
Statement: {hyp}

Does the contract entail the statement, contradict it, or not mention it?
Answer in JSON with keys: verdict (one of entailment, contradiction, not_mentioned),
confidence (0 to 1), quotes (list of supporting quotes), rationale (a short rationale). /no_think"""
TAIL_STRICT = """
Statement: {hyp}

Use only the contract. Answer in JSON with keys: verdict (one of entailment, contradiction, not_mentioned),
confidence (0 to 1), quotes (list of quotes copied exactly, word for word, from the contract), rationale (a short rationale).
If the contract does not address the statement, use not_mentioned and an empty list of quotes. /no_think"""
TAILS = {"plain": TAIL_PLAIN, "strict": TAIL_STRICT}

VERDICTS = {
    "entailment": "Entailment", "entailed": "Entailment", "entails": "Entailment",
    "contradiction": "Contradiction", "contradicted": "Contradiction", "contradicts": "Contradiction",
    "notmentioned": "NotMentioned", "neutral": "NotMentioned",
}


def norm_verdict(v):
    """Map a model's verdict string to a gold label, or 'Invalid'."""
    key = "".join(ch for ch in str(v).lower() if ch.isalpha())
    return VERDICTS.get(key, "Invalid")


def ask(model, prompt, host, num_ctx, num_predict):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "stream": False, "format": "json", "think": False,
                       "options": {"temperature": 0, "seed": 7, "num_predict": num_predict,
                                   "num_ctx": num_ctx}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["message"]["content"]


def parse(text):
    try:
        d = json.loads(text)
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def pick_docs(documents, n, seed=7):
    """The same random sample for every model and prompt."""
    idx = list(range(len(documents)))
    if n and n < len(idx):
        idx = sorted(random.Random(seed).sample(idx, n))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="plain", choices=sorted(TAILS))
    ap.add_argument("--docs", type=int, default=48, help="contracts to sample (0 = all)")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--num-ctx", type=int, default=16384); ap.add_argument("--num-predict", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.load(open(a.data, encoding="utf-8"))
    labels = data["labels"]
    chosen = pick_docs(data["documents"], a.docs)
    mine = [i for k, i in enumerate(chosen) if k % a.shards == a.shard]
    out = []
    for i in mine:
        doc = data["documents"][i]
        ann = doc["annotation_sets"][0]["annotations"]
        head = HEAD.format(text=doc["text"])
        for key in sorted(labels):
            hyp = labels[key]["hypothesis"]
            gold = ann[key]
            t0 = time.time()
            raw, err = "", None
            for attempt in range(3):  # the local server sometimes answers 500; retry, then record the error
                try:
                    raw = ask(a.model, head + TAILS[a.prompt].format(hyp=hyp), a.host, a.num_ctx, a.num_predict)
                    err = None
                    break
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    print("retry", doc["id"], key, err, flush=True)
                    time.sleep(10)
            d = parse(raw) if err is None else None
            rec = {"doc": doc["id"], "doc_index": i, "key": key, "model": a.model, "prompt": a.prompt,
                   "gold": gold["choice"], "gold_spans": [doc["spans"][s] for s in gold["spans"]],
                   "seconds": round(time.time() - t0, 1), "raw": raw, "parsed": d is not None}
            if err:
                rec["error"] = err
            if d is not None:
                rec["verdict"] = norm_verdict(d.get("verdict"))
                rec["draft"] = d
            out.append(rec)
            print(doc["id"], key, gold["choice"], rec.get("verdict"), rec["seconds"], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)  # keep partial results if a later contract fails
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
