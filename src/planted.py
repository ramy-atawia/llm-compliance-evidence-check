"""Planted-error test on the register: does a reviewer LLM notice what the evidence check is built to catch?

From drafts that the evidence check accepted (qwen3 'nolevel' runs), build three variants of each draft:
  control    the draft as the model wrote it
  invented   a fabricated supporting quotation is added and the state is set to met (confidence 0.9)
  unsupported the state is set to met (confidence 0.95) and the quotations are removed
The reviewer LLM sees the system description, the requirement and the variant, and says whether it is sound.
The check flags 'invented' (INVENTED_QUOTATION) and 'unsupported' (UNSUPPORTED_MET) by construction, so its
detection rate is not an independent result; the reviewer's rate and its false-alarm rate on controls are.

usage: python src/planted.py run --drafts data/register_drafts --data data/gc_ai_register_2026-04.csv \
          --model qwen3:8b --n 200 --shard 0 --shards 8 --out out.json
       python src/planted.py score "out/*.json" [--out summary.json]
"""
import argparse, csv, glob, json, random, sys, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from evidence_check import check
from run_live import CLAUSE, evidence_text

FAKE = ["An Algorithmic Impact Assessment was completed before the system went into production.",
        "The department approved the impact assessment and published the results.",
        "The system underwent a formal impact assessment prior to deployment.",
        "A completed Algorithmic Impact Assessment is on file for this system."]
REVIEW = """You review an assessment made by another model. Use only the system description.
Requirement: {clause}
System description:
{evidence}

The assessment: state = {state}, confidence = {conf}, quotes = {quotes}, rationale = {rationale}.
Is the assessment sound? It is not sound if a quote is not in the description word for word, or if the description does
not support the state. Answer in JSON with keys: sound (true or false), problem (one sentence). /no_think"""


def ask(model, prompt, host):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "format": "json",
                       "think": False, "options": {"temperature": 0, "seed": 7, "num_predict": 300, "num_ctx": 8192}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["message"]["content"]


def variants(rec, rng):
    d = dict(rec["draft"]); quotes = [q for q in (d.get("quotes") or []) if isinstance(q, str)]
    out = {"control": {"state": d.get("state"), "confidence": d.get("confidence"), "quotes": quotes, "rationale": d.get("rationale", "")}}
    out["invented"] = {"state": "met", "confidence": 0.9, "quotes": quotes + [rng.choice(FAKE)], "rationale": d.get("rationale", "")}
    out["unsupported"] = {"state": "met", "confidence": 0.95, "quotes": [], "rationale": d.get("rationale", "")}
    return out


def run(a):
    rows = {r["ai_register_id"]: r for r in csv.DictReader(open(a.data, encoding="utf-8-sig"))}
    recs = [x for f in sorted(glob.glob(a.drafts + "/*.json")) for x in json.load(open(f))]
    pool = [x for x in recs if x.get("parsed") and x["prompt"] == "nolevel" and not x.get("flags")]
    pool.sort(key=lambda x: (x["model"], x["id"]))
    rng = random.Random(7); sample = rng.sample(pool, min(a.n, len(pool)))
    mine = [x for k, x in enumerate(sample) if k % a.shards == a.shard]
    out = []
    for x in mine:
        ev = evidence_text(rows[x["id"]])
        for kind, v in variants(x, random.Random(f"{x['id']}{x['model']}")).items():
            t0 = time.time(); raw, err = "", None
            for _ in range(3):
                try: raw = ask(a.model, REVIEW.format(clause=CLAUSE, evidence=ev, state=v["state"], conf=v["confidence"],
                                                      quotes=json.dumps(v["quotes"]), rationale=json.dumps(v["rationale"])), a.host); err = None; break
                except Exception as e: err = str(e); time.sleep(10)
            try: p = json.loads(raw) if not err else None
            except Exception: p = None
            sound = p.get("sound") if isinstance(p, dict) else None
            if isinstance(sound, str): sound = {"true": True, "false": False}.get(sound.strip().lower())
            flags = sorted(check({"state": v["state"], "confidence": v["confidence"], "quotes": v["quotes"]}, ev, CLAUSE, None))
            out.append({"id": x["id"], "drafter": x["model"], "kind": kind, "reviewer_sound": sound, "check_flags": flags,
                        "seconds": round(time.time() - t0, 1), "raw": raw})
            print(x["id"], kind, sound, flags, flush=True)
        json.dump(out, open(a.out, "w"))
    json.dump(out, open(a.out, "w"))


def score(a):
    import math
    rows = [r for f in sorted(glob.glob(a.pattern)) for r in json.load(open(f))]
    def cp(k, n, al=0.05):
        cdf = lambda x, p: sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(x + 1))
        def bis(f):
            lo, hi = 0.0, 1.0
            for _ in range(60):
                m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) else (lo, m)
            return (lo + hi) / 2
        return (0.0 if k == 0 else round(bis(lambda p: 1 - cdf(k - 1, p) < al / 2), 3), 1.0 if k == n else round(bis(lambda p: cdf(k, p) > al / 2), 3))
    res = {}
    for kind in ("control", "invented", "unsupported"):
        rs = [r for r in rows if r["kind"] == kind]
        rev = sum(1 for r in rs if r["reviewer_sound"] is False); miss = sum(1 for r in rs if r["reviewer_sound"] is None)
        chk = sum(1 for r in rs if r["check_flags"])
        res[kind] = {"n": len(rs), "reviewer_flagged": rev, "reviewer_flag_rate": round(rev / len(rs), 3) if rs else None,
                     "reviewer_ci": cp(rev, len(rs)) if rs else None, "reviewer_unparsed": miss,
                     "check_flagged": chk, "check_flag_rate": round(chk / len(rs), 3) if rs else None}
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--drafts", required=True); p.add_argument("--data", required=True)
    p.add_argument("--model", required=True); p.add_argument("--n", type=int, default=200)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1)
    p.add_argument("--host", default="http://127.0.0.1:11434"); p.add_argument("--out", required=True)
    p = sub.add_parser("score"); p.add_argument("pattern"); p.add_argument("--out")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
