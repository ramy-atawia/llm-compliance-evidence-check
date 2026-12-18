"""Decision-model leg: read option probabilities from a frozen open model instead of asking it to write JSON.

Uses SemIf (T. Lee, MIT, commit 23cf1f3) with Qwen3.5-4B Q4_K_M on llama.cpp, CPU only. One forward pass per
question; the model writes no text, so there is no quotation to check. The probability is the signal under test.

  python src/decision_leg.py cnli  --data test.json --split test --docs 48 --shard 0 --shards 8 --gguf F --out o.json
  python src/decision_leg.py aireg --items items.json --shard 0 --shards 4 --gguf F --out o.json
"""
import argparse, json, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])

SOURCE, REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CNLI_OPTIONS = [
    {"id": "Entailment", "description": "The contract states, or clearly implies, that the statement is true."},
    {"id": "Contradiction", "description": "The contract states the opposite of the statement."},
    {"id": "NotMentioned", "description": "The contract does not address the statement."},
]
AIREG_OPTIONS = [{"id": str(i), "description": d} for i, d in enumerate(
    ["Very low probability of compliance with the Article.", "Low probability of compliance with the Article.",
     "Moderate probability of compliance with the Article.", "High probability of compliance with the Article.",
     "Very high probability of compliance with the Article."], start=1)]


def cnli_rows(doc, labels):
    """17 questions about one contract: the same state, so the contract is prefilled once."""
    return [{"id": f"{doc['id']}|{key}", "state": doc["text"],
             "question": f'Statement: "{labels[key]["hypothesis"]}"\nWhat does the contract say about this statement?',
             "options": CNLI_OPTIONS} for key in sorted(labels)]


def aireg_row(item):
    return {"id": item["id"], "state": item["doc"],
            "question": ("Judge the documentation excerpt against this Article of the EU AI Act. Ignore any self-assessment in the "
                         "documentation.\n\nArticle:\n" + item["article_text"] + "\n\nHow likely is it that the excerpt complies with the Article?"),
            "options": AIREG_OPTIONS}


def load(gguf, threads, max_tokens):
    from semif_phase1 import llamacpp_backend as lb
    model, tok, meta = lb.load_model(SOURCE, REVISION, gguf, threads=threads, context_tokens=max_tokens)
    return lb, model, tok, meta


def run_cnli(a):
    from run_cnli import pick_docs
    data = json.load(open(a.data, encoding="utf-8"))
    chosen = pick_docs(data["documents"], a.docs)
    mine = [i for k, i in enumerate(chosen) if k % a.shards == a.shard]
    lb, model, tok, meta = load(a.gguf, a.threads, a.max_tokens)
    out = []
    for i in mine:
        doc = data["documents"][i]; ann = doc["annotation_sets"][0]["annotations"]
        rows = cnli_rows(doc, data["labels"]); t0 = time.time()
        try:
            results, timing = lb.score_shared(model, tok, rows, meta, a.max_tokens)
        except Exception as e:
            print("skip", doc["id"], type(e).__name__, str(e)[:200], flush=True)
            out.append({"doc": doc["id"], "doc_index": i, "skipped": f"{type(e).__name__}: {str(e)[:200]}"}); continue
        for r in results:
            key = r["id"].split("|", 1)[1]
            out.append({"doc": doc["id"], "doc_index": i, "key": key, "gold": ann[key]["choice"], "split": a.split,
                        "options": r["option_ids"], "probabilities": r["probabilities"], "logits": r["option_logits"],
                        "input_tokens": r["input_tokens"]})
        print(doc["id"], len(results), round(time.time() - t0, 1), "s", flush=True)
        json.dump(out, open(a.out, "w"))
    json.dump(out, open(a.out, "w"))
    json.dump(meta, open(a.out + ".meta.json", "w"), default=str)


def run_aireg(a):
    items = json.load(open(a.items))
    mine = [it for k, it in enumerate(items) if k % a.shards == a.shard]
    lb, model, tok, meta = load(a.gguf, a.threads, a.max_tokens)
    out = []
    for it in mine:
        t0 = time.time()
        try:
            r = lb.score(model, tok, aireg_row(it), meta, a.max_tokens)
        except Exception as e:
            print("skip", it["id"], str(e)[:200], flush=True)
            out.append({"id": it["id"], "skipped": f"{type(e).__name__}: {str(e)[:200]}"}); continue
        out.append({"id": it["id"], "probabilities": r["probabilities"], "input_tokens": r["input_tokens"]})
        print(it["id"], [round(p, 2) for p in r["probabilities"]], round(time.time() - t0, 1), "s", flush=True)
        json.dump(out, open(a.out, "w"))
    json.dump(out, open(a.out, "w"))
    json.dump(meta, open(a.out + ".meta.json", "w"), default=str)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cnli", "aireg"):
        p = sub.add_parser(name)
        p.add_argument("--gguf", required=True); p.add_argument("--threads", type=int, default=None)
        p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1)
        p.add_argument("--max-tokens", type=int, default=16384); p.add_argument("--out", required=True)
        if name == "cnli":
            p.add_argument("--data", required=True); p.add_argument("--split", default="test"); p.add_argument("--docs", type=int, default=48)
        else:
            p.add_argument("--items", required=True)
    a = ap.parse_args()
    run_cnli(a) if a.cmd == "cnli" else run_aireg(a)


if __name__ == "__main__":
    main()
