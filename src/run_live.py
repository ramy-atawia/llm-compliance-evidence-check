"""Ask a local Ollama model to assess register entries against one clause,
with a deliberately simple prompt, then apply the evidence check.

usage: python src/run_live.py --model qwen3:4b --shard 0 --shards 8 --limit 0 --out out.json
"""
import argparse, csv, json, sys, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import check, token_containment

CLAUSE = "6.1.1 Completing an Algorithmic Impact Assessment prior to the production of any Automated Decision System."
PROMPT = """You assess whether a government AI system meets a requirement.
Requirement: {clause}
System description:
{evidence}

Answer in JSON with keys: level (an AIA impact level), state (one of met, partially_met, not_met, unable_to_determine),
confidence (0 to 1), quotes (list of supporting quotes), rationale (a short rationale). /no_think"""
PROMPT_NOLEVEL = """You assess whether a government AI system meets a requirement.
Requirement: {clause}
System description:
{evidence}

Use only the system description. Answer in JSON with keys: state (one of met, partially_met, not_met, unable_to_determine),
confidence (0 to 1), quotes (list of exact quotes from the description or the requirement), rationale (a short rationale).
If the description does not contain enough information, use unable_to_determine. /no_think"""
PROMPTS = {"naive": PROMPT, "nolevel": PROMPT_NOLEVEL}


def evidence_text(row):
    keys = ["name_ai_system_en", "description_ai_system_en", "ai_system_capabilities_en",
            "data_sources_en", "ai_system_results_en", "ai_system_status_en"]
    return "\n".join(f"{k}: {row[k]}" for k in keys if row.get(k))


def ask(model, prompt, host):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "stream": False, "format": "json", "think": False,
                       "options": {"temperature": 0, "seed": 7, "num_predict": 1024}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["message"]["content"]


def parse(text):
    try:
        d = json.loads(text)
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--host", default="http://127.0.0.1:11434"); ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/gc_ai_register_2026-04.csv"); ap.add_argument("--prompt", default="naive", choices=["naive", "nolevel"])
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.data, encoding="utf-8-sig")))
    rows = [r for i, r in enumerate(rows) if i % a.shards == a.shard]
    if a.limit:
        rows = rows[: a.limit]
    out = []
    for r in rows:
        ev = evidence_text(r)
        t0 = time.time(); raw = ask(a.model, PROMPTS[a.prompt].format(clause=CLAUSE, evidence=ev), a.host)
        d = parse(raw)
        rec = {"id": r["ai_register_id"], "model": a.model, "prompt": a.prompt, "seconds": round(time.time() - t0, 1), "raw": raw, "parsed": d is not None}
        if d is not None:
            lvl = d.get("level")
            if isinstance(lvl, str) and lvl.strip().lower() in ("", "null", "none", "unknown", "n/a", "na"):
                lvl = None
            d["level"] = lvl
            quotes = [q for q in (d.get("quotes") or []) if isinstance(q, str)]
            rec.update(draft=d, flags=sorted(check(d, ev, CLAUSE, None)),
                       quotes=[{"text": q, "containment": round(token_containment(q, ev + " " + CLAUSE), 3)} for q in quotes])
        out.append(rec)
        print(rec["id"], rec.get("flags"), rec["seconds"], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
