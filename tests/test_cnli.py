import json, sys, os, subprocess, threading, tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import run_cnli, score_cnli
from score_cnli import norm_index, locate, overlaps, evaluate

TEXT = "1. The Receiving Party shall not disclose Confidential Information.\n2. This Agreement terminates after two years."
HYPS = {"nda-1": "Receiving Party shall not disclose Confidential Information to third parties.",
        "nda-2": "Agreement shall terminate after one year."}


def rec(verdict, quotes, gold, spans, conf=0.5):
    return {"doc": 1, "doc_index": 0, "key": "nda-1", "gold": gold, "gold_spans": spans, "parsed": True,
            "verdict": verdict, "draft": {"verdict": verdict, "confidence": conf, "quotes": quotes}}


def ev(r):
    return evaluate(r, {}, {0: TEXT}, HYPS)


def test_locate_ignores_case_and_punctuation():
    n, idx = norm_index(TEXT)
    (s, e), = locate("shall NOT disclose, Confidential Information", n, idx)
    assert TEXT[s:e].lower().startswith("shall not disclose")
    assert TEXT[s:e].endswith("Information")


def test_overlap():
    assert overlaps([(5, 10)], [(9, 20)]) and not overlaps([(5, 9)], [(9, 20)])


def test_right_verdict_with_gold_quote_is_accepted():
    r = ev(rec("Entailment", ["shall not disclose Confidential Information"], "Entailment", [[26, 70]]))
    assert r["correct"] and r["accepted"] and r["has_hit"] and r["flags"] == []


def test_invented_quote_rejected():
    r = ev(rec("Entailment", ["The Receiving Party may never speak to anyone"], "Entailment", [[26, 70]]))
    assert "INVENTED_QUOTATION" in r["flags"] and "UNSUPPORTED_MET" in r["flags"] and not r["accepted"] and r["invented"] == 1


def test_requirement_echo_is_not_evidence():
    r = ev(rec("Entailment", [HYPS["nda-1"]], "NotMentioned", []))
    assert "REQUIREMENT_ONLY" in r["flags"] and "UNSUPPORTED_MET" in r["flags"] and r["echo"] == 1 and not r["correct"]


def test_grounded_but_wrong_is_accepted():
    # real quote from the contract, wrong verdict: the check cannot see this
    r = ev(rec("Contradiction", ["This Agreement terminates after two years"], "NotMentioned", []))
    assert r["accepted"] and not r["correct"]


def test_not_mentioned_without_quotes_is_clean_and_overconfidence_flagged_only_when_ungrounded():
    assert ev(rec("NotMentioned", [], "NotMentioned", [], conf=0.95))["accepted"]
    assert "OVERCONFIDENT" in ev(rec("Entailment", ["made up"], "Entailment", [[0, 5]], conf=0.9))["flags"]


def test_verdict_names():
    assert run_cnli.norm_verdict("not mentioned") == "NotMentioned"
    assert run_cnli.norm_verdict("Entailed") == "Entailment"
    assert run_cnli.norm_verdict("maybe") == "Invalid"


def test_pipeline_with_stub_server():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"message": {"content": json.dumps(
                {"verdict": "entailment", "confidence": 0.9, "quotes": ["shall not disclose Confidential Information"], "rationale": "x"})}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    d = tempfile.mkdtemp()
    data = {"labels": {k: {"hypothesis": v} for k, v in HYPS.items()},
            "documents": [{"id": 1, "text": TEXT, "spans": [[26, 70]],
                           "annotation_sets": [{"annotations": {"nda-1": {"choice": "Entailment", "spans": [0]},
                                                                 "nda-2": {"choice": "NotMentioned", "spans": []}}}]}]}
    json.dump(data, open(f"{d}/t.json", "w"))
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    subprocess.run([sys.executable, f"{src}/run_cnli.py", "--data", f"{d}/t.json", "--model", "stub", "--docs", "0",
                    "--host", f"http://127.0.0.1:{srv.server_port}", "--out", f"{d}/r.json"], check=True, capture_output=True)
    out = subprocess.run([sys.executable, f"{src}/score_cnli.py", f"{d}/r.json", "--data", f"{d}/t.json", "--out", f"{d}/s.json"],
                         check=True, capture_output=True, text=True).stdout
    s = json.load(open(f"{d}/s.json"))["stub|plain"]
    assert s["pairs"] == 2 and s["accuracy"]["k"] == 1 and s["evidence_hit_when_right"]["k"] == 1
    assert s["accepted_definite_wrong"]["k"] == 1  # the stub says entailment for the NotMentioned pair too, with a real quote
