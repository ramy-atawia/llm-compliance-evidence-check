"""Runner-only. Download three AIDev tables (CC BY 4.0, pinned commit) and write AGGREGATE review statistics only.
No user names, no PR text and no third-party rows are written."""
import json, sys, urllib.request, hashlib, os
import pandas as pd
import pyarrow.parquet as pq

SHA = "b8dc67df93e7c11f6f20c84129db7232eb1ec253"
BASE = "https://huggingface.co/datasets/hao-li/AIDev/resolve/" + SHA + "/"

def fetch(name):
    p = "/tmp/" + name
    if not os.path.exists(p):
        urllib.request.urlretrieve(BASE + name, p)
    return p

def cols(path, want):
    have = pq.ParquetFile(path).schema.names
    return [c for c in want if c in have], have

pr_p = fetch("pull_request.parquet")
rv_p = fetch("pr_reviews.parquet")
rc_p = fetch("pr_review_comments.parquet")
c, have_pr = cols(pr_p, ["id", "user", "created_at", "merged_at", "state", "agent"])
pr = pd.read_parquet(pr_p, columns=c)
c, have_rv = cols(rv_p, ["id", "pr_id", "pull_request_review_id", "user", "user_type", "state", "submitted_at", "body"])
rv = pd.read_parquet(rv_p, columns=c)
c, have_rc = cols(rc_p, ["pull_request_review_id", "pr_id", "user", "user_type"])
rc = pd.read_parquet(rc_p, columns=c)

out = {"columns": {"pull_request": have_pr, "pr_reviews": have_rv, "pr_review_comments": have_rc},
       "rows": {"pull_request": len(pr), "pr_reviews": len(rv), "pr_review_comments": len(rc)}}

pr["id"] = pr["id"].astype(str); rv["pr_id"] = rv["pr_id"].astype(str)
pr["created"] = pd.to_datetime(pr["created_at"], utc=True, errors="coerce")
rv["sub"] = pd.to_datetime(rv["submitted_at"], utc=True, errors="coerce")
m = rv.merge(pr[["id", "user", "created", "merged_at", "agent"]].rename(columns={"id": "pr_id", "user": "author"}), on="pr_id", how="inner")
out["reviews_joined_to_pr"] = len(m)
out["user_type_counts"] = m["user_type"].value_counts().to_dict()
h = m[(m["user_type"] != "Bot") & (m["user"] != m["author"])].copy()   # human reviewers other than the PR author
out["human_reviews"] = len(h)
out["human_reviewers"] = int(h["user"].nunique())
out["prs_with_human_review"] = int(h["pr_id"].nunique())
out["prs_total"] = len(pr)
out["state_counts_human"] = h["state"].value_counts().to_dict()
h["secs"] = (h["sub"] - h["created"]).dt.total_seconds()
h["empty"] = h["body"].fillna("").str.strip().eq("")
a = h[h["state"] == "APPROVED"].copy()
out["approvals"] = len(a)
out["approvals_empty_body"] = round(float(a["empty"].mean()), 4) if len(a) else None
q = a["secs"].dropna().quantile([.05, .25, .5, .75, .95]).round(1)
out["approval_seconds_after_pr_created_quantiles"] = {str(k): float(v) for k, v in q.items()}
for t in (60, 300, 3600):
    out[f"approvals_within_{t}s"] = round(float((a["secs"].between(0, t)).mean()), 4) if len(a) else None
out["approvals_within_60s_and_empty"] = round(float((a["secs"].between(0, 60) & a["empty"]).mean()), 4) if len(a) else None
# first human review per PR
f = h.sort_values("sub").groupby("pr_id").first()
out["first_review_state"] = f["state"].value_counts().to_dict()
# per reviewer: approve-only reviewers (>=5 reviews, no CHANGES_REQUESTED, no inline comments)
if "pull_request_review_id" in rv.columns and "pull_request_review_id" in rc.columns:
    cm = set(rc["pull_request_review_id"].dropna().astype(str))
    h["has_inline"] = h["pull_request_review_id"].astype(str).isin(cm)
else:
    h["has_inline"] = False
    out["note_inline"] = "pull_request_review_id not in both tables; inline-comment test skipped"
g = h.groupby("user").agg(n=("state", "size"), appr=("state", lambda s: (s == "APPROVED").mean()),
                          chg=("state", lambda s: (s == "CHANGES_REQUESTED").sum()),
                          inline=("has_inline", "sum"), empty=("empty", "mean"), med=("secs", "median"))
for k in (5, 20):
    gg = g[g["n"] >= k]
    out[f"reviewers_ge{k}"] = len(gg)
    if len(gg):
        out[f"reviewers_ge{k}_never_request_changes_no_inline"] = round(float(((gg["chg"] == 0) & (gg["inline"] == 0)).mean()), 4)
        out[f"reviewers_ge{k}_approve_share_ge90"] = round(float((gg["appr"] >= .9).mean()), 4)
        out[f"reviewers_ge{k}_all_approve_ge90_no_changes_no_inline"] = round(float(((gg["appr"] >= .9) & (gg["chg"] == 0) & (gg["inline"] == 0)).mean()), 4)
# by agent
ag = {}
for name, d in h.groupby("agent"):
    ap = d[d["state"] == "APPROVED"]
    ag[str(name)] = {"human_reviews": len(d), "approval_share": round(float((d["state"] == "APPROVED").mean()), 4),
                     "median_approval_secs": float(ap["secs"].median()) if len(ap) else None}
out["by_agent"] = ag
os.makedirs("out", exist_ok=True)
json.dump(out, open("out/aidev_review.json", "w"), indent=1)
print(json.dumps(out, indent=1))
