import importlib.util, json, pathlib, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]

def test_runs_on_synthetic(tmp_path):
    import random
    r = random.Random(1); items = []
    for i in range(60):
        sig = i % 2 == 0
        base = " ".join(r.choice("abcdefgh") + str(r.randint(0, 9)) for _ in range(30))
        new = base + (" extra words added here and there" * 3 if sig else "")
        mk = lambda s: {"title": "t", "statement": s, "discussion": s}
        items.append({"id": str(i), "significant": sig, "types": ["Adds control text"] if sig else [], "old": mk(base), "new": mk(new)})
    p = tmp_path / "items.json"; p.write_text(json.dumps(items))
    out = subprocess.run([sys.executable, "-I", str(ROOT / "src/diff_baseline.py"), "--items", str(p)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    d = json.loads(out.stdout)
    assert d["models"]["logistic"]["accuracy"] > 0.9
