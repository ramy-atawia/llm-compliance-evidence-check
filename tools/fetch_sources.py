"""Runs on a GitHub runner (the sandbox cannot reach these hosts). Finds and downloads the NIST spreadsheets and
probes AIDev, then writes ONLY a manifest (URLs, sha256, sizes, sheet names, headers, row counts, 3 sample rows)
to out/. Raw third-party files are not committed; experiment workflows download them again by URL + sha256.
"""
import hashlib, html, io, json, os, re, sys, urllib.parse, urllib.request

UA = {"User-Agent": "Mozilla/5.0 (research; llm-compliance-evidence-check)"}
PAGES = {
    "sp800_53": "https://csrc.nist.gov/pubs/sp/800/53/r5/upd1/final",
    "sp800_53_rev4": "https://csrc.nist.gov/pubs/sp/800/53/r4/upd3/final",
    "csf_refs": "https://www.nist.gov/cyberframework/informative-references",
    "csf_refs2": "https://www.nist.gov/informative-references",
    "csf_main": "https://www.nist.gov/cyberframework",
    "csf_pubs": "https://csrc.nist.gov/pubs/cswp/29/the-nist-cybersecurity-framework-csf-20/final",
}
KEEP = re.compile(r"(comparison|rev4|r4|transition|mapping|crosswalk|informative|reference|csf|800-53|controls)", re.I)
os.makedirs("out/files", exist_ok=True)


def get(url, binary=False):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    return data if binary else data.decode("utf-8", "replace")


def summarise(name, data):
    out = {}
    try:
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        for ws in wb.worksheets:
            rows = []
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i >= 40:
                    break
                rows.append([("" if v is None else str(v))[:160] for v in row[:14]])
            out[ws.title] = {"max_row": ws.max_row, "max_col": ws.max_column, "first_rows": rows}
    except Exception as e:
        out["error"] = str(e)[:300]
    return out


manifest = {"pages": {}, "files": [], "aidev": {}}
seen = set()
for key, page in PAGES.items():
    try:
        h = get(page)
    except Exception as e:
        manifest["pages"][key] = {"url": page, "error": str(e)[:200]}; continue
    links = sorted({html.unescape(m) for m in re.findall(r'href="([^"]+\.(?:xlsx|xls|csv|json))"', h, re.I)})
    links = [urllib.parse.urljoin(page, l) for l in links]
    manifest["pages"][key] = {"url": page, "links": links}
    for u in links:
        if u in seen or not KEEP.search(u):
            continue
        seen.add(u)
        try:
            data = get(u, binary=True)
        except Exception as e:
            manifest["files"].append({"url": u, "error": str(e)[:200]}); continue
        rec = {"url": u, "page": key, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if u.lower().endswith((".xlsx", ".xls")) and len(data) < 60_000_000:
            rec["sheets"] = summarise(u, data)
        manifest["files"].append(rec)
        print("got", u, len(data), flush=True)

# AIDev on Hugging Face: file list and table schemas
try:
    info = json.loads(get("https://huggingface.co/api/datasets/hao-li/AIDev"))
    manifest["aidev"]["sha"] = info.get("sha")
    manifest["aidev"]["license"] = (info.get("cardData") or {}).get("license")
    manifest["aidev"]["files"] = [s["rfilename"] for s in info.get("siblings", [])]
    sp = json.loads(get("https://datasets-server.huggingface.co/splits?dataset=hao-li/AIDev"))
    tables = {}
    for s in sp.get("splits", []):
        q = urllib.parse.urlencode({"dataset": "hao-li/AIDev", "config": s["config"], "split": s["split"]})
        try:
            fr = json.loads(get("https://datasets-server.huggingface.co/first-rows?" + q))
            sz = json.loads(get("https://datasets-server.huggingface.co/size?dataset=hao-li/AIDev"))
            tables[s["config"]] = {"columns": [f["name"] for f in fr.get("features", [])],
                                   "sample": [{k: str(v)[:120] for k, v in r["row"].items()} for r in fr.get("rows", [])[:2]]}
            manifest["aidev"]["size"] = sz.get("size")
        except Exception as e:
            tables[s["config"]] = {"error": str(e)[:200]}
    manifest["aidev"]["tables"] = tables
except Exception as e:
    manifest["aidev"]["error"] = str(e)[:300]

json.dump(manifest, open("out/manifest.json", "w"), indent=1)
print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in manifest.items()}))
