import json, sys, os, subprocess, threading, tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
SRC = os.path.join(os.path.dirname(__file__), "..", "src")
TEXT = "1. The Receiving Party shall not disclose Confidential Information.\n2. This Agreement terminates after two years."
HYPS = {"nda-1": "Receiving Party shall not disclose Confidential Information to third parties."}


def setup():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msgs = req["messages"]; last = msgs[-1]["content"]
            if len(msgs) > 1:      # revision: now quote correctly
                ans = {"verdict": "entailment", "confidence": 0.7, "quotes": ["shall not disclose Confidential Information"], "rationale": "r"}
            elif last.startswith("You review"):
                ans = {"correct": False, "reason": "x"}
            elif last.startswith("Statement:"):
                ans = {"supports": True, "reason": "x"}
            else:                  # first draft: invented quote
                ans = {"verdict": "entailment", "confidence": 0.9, "quotes": ["Parties may never talk"], "rationale": "r"}
            body = json.dumps({"message": {"content": json.dumps(ans)}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    d = tempfile.mkdtemp()
    data = {"labels": {k: {"hypothesis": v} for k, v in HYPS.items()},
            "documents": [{"id": 1, "text": TEXT, "spans": [[26, 70]],
                           "annotation_sets": [{"annotations": {"nda-1": {"choice": "Entailment", "spans": [0]}}}]}]}
    json.dump(data, open(f"{d}/t.json", "w"))
    os.makedirs(f"{d}/drafts")
    draft = {"doc": 1, "doc_index": 0, "key": "nda-1", "model": "s", "prompt": "plain", "gold": "Entailment", "gold_spans": [[26, 70]],
             "raw": "{}", "parsed": True, "verdict": "Entailment",
             "draft": {"verdict": "entailment", "confidence": 0.9, "quotes": ["Parties may never talk"]}}
    json.dump([draft], open(f"{d}/drafts/0.json", "w"))
    return srv, d


def run(srv, d, phase):
    subprocess.run([sys.executable, f"{SRC}/cnli_followup.py", "--phase", phase, "--data", f"{d}/t.json", "--drafts", f"{d}/drafts",
                    "--model", "stub", "--host", f"http://127.0.0.1:{srv.server_port}", "--out", f"{d}/{phase}.json"],
                   check=True, capture_output=True)
    return json.load(open(f"{d}/{phase}.json"))


def test_revise_repairs_invented_quote():
    srv, d = setup()
    (r,) = run(srv, d, "revise")
    assert r["rounds_used"] == 1 and r["parsed"] and r["draft"]["quotes"] == ["shall not disclose Confidential Information"]
    assert r["revisions"][0]["flags_before"] and r["verdict"] == "Entailment"


def test_judge_records_review_but_no_support_without_verified_quote():
    srv, d = setup()
    (r,) = run(srv, d, "judge")
    assert r["review"] is False and "support" not in r and "INVENTED_QUOTATION" in r["flags"]


def test_scorer_runs_on_followup_outputs():
    srv, d = setup()
    run(srv, d, "judge"); run(srv, d, "revise")
    subprocess.run([sys.executable, f"{SRC}/score_followup.py", "--data", f"{d}/t.json", "--drafts", f"{d}/drafts",
                    "--judge", f"{d}/judge.json", "--revised", f"{d}/revise.json", "--out", f"{d}/o.json"],
                   check=True, capture_output=True)
    o = json.load(open(f"{d}/o.json"))
    assert o["judge"]["detectors"]["check"]["caught"]["k"] == 0       # the draft is right (Entailment), so nothing wrong to catch
    assert o["judge"]["detectors"]["check"]["false_alarm"]["k"] == 1  # but the check rejected it (invented quote)
    assert o["revise"]["originally_rejected"] == 1 and o["revise"]["rejected_now_accepted"] == 1
