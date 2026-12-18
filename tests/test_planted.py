import json, sys, os, subprocess, threading, tempfile, glob
from http.server import BaseHTTPRequestHandler, HTTPServer
SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def test_planted_pipeline_with_stub():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"message": {"content": json.dumps({"sound": True, "problem": ""})}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/dr")
    open(f"{d}/r.csv", "w").write("ai_register_id,name_ai_system_en,description_ai_system_en\n1,Sys,Reads forms and sorts them\n")
    json.dump([{"id": "1", "model": "m", "prompt": "nolevel", "parsed": True, "flags": [],
                "draft": {"state": "unable_to_determine", "confidence": 0.3, "quotes": [], "rationale": "r"}}], open(f"{d}/dr/0.json", "w"))
    subprocess.run([sys.executable, f"{SRC}/planted.py", "run", "--drafts", f"{d}/dr", "--data", f"{d}/r.csv", "--model", "stub",
                    "--host", f"http://127.0.0.1:{srv.server_port}", "--out", f"{d}/o.json"], check=True, capture_output=True)
    out = subprocess.run([sys.executable, f"{SRC}/planted.py", "score", f"{d}/o.json"], check=True, capture_output=True, text=True).stdout
    s = json.loads(out)
    assert s["control"]["check_flagged"] == 0 and s["invented"]["check_flagged"] == 1 and s["unsupported"]["check_flagged"] == 1
    assert s["invented"]["reviewer_flagged"] == 0   # a reviewer that always says sound misses every planted error
