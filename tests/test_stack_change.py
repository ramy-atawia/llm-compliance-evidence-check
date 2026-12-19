import json, pathlib, subprocess, sys, random
ROOT = pathlib.Path(__file__).resolve().parents[1]

def test_runs(tmp_path):
    r = random.Random(2); items, recs = [], []
    for i in range(80):
        sig = i % 2 == 0
        base = " ".join(r.choice("abcdefgh") + str(r.randint(0, 9)) for _ in range(30))
        new = base + (" extra words added here" * 3 if sig else "")
        mk = lambda s: {"title": "t", "statement": s, "discussion": s}
        items.append({"id": f"X-{i}", "significant": sig, "types": [], "old": mk(base), "new": mk(new)})
        recs.append({"id": f"X-{i}", "answer": {"significant": True, "types": ["Adds control text"], "quotes": ["extra words"]}})
    (tmp_path / "items.json").write_text(json.dumps(items))
    d = tmp_path / "m"; d.mkdir(); (d / "0.json").write_text(json.dumps(recs))
    o = subprocess.run([sys.executable, "-I", str(ROOT / "src/stack_change.py"), "--items", str(tmp_path / "items.json"), "--records", f"m={d}"], capture_output=True, text=True, cwd=str(ROOT / "src"))
    assert o.returncode == 0, o.stderr
    res = json.loads(o.stdout)["results"]
    assert res["logistic/diff_plus_llm_m"]["accuracy"] > 0.9
