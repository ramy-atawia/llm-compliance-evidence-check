"""Decision model for the SP 800-53 change task: text-difference features plus the LLM's answers, calibrated.
Out-of-fold probabilities from repeated 5-fold cross-validation. Variants: diff only, LLM only, diff + LLM.
Reports accuracy, AUROC, expected calibration error and the accuracy of the most confident share of controls."""
import argparse, json, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from diff_baseline import feats, TYPES, boot_acc


def quote_ok_any(q, it):
    import re
    nz = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
    txt = " ".join(nz(it[w][k]) for w in ("old", "new") for k in ("title", "statement", "discussion"))
    return nz(q) in txt


def llm_feats(items_by_id, recs_by_id):
    """Per control: significant (1/0, 0.5 if missing), predicted types (8 flags), number of types, quotes, invented flag."""
    out = {}
    for cid, it in items_by_id.items():
        r = recs_by_id.get(cid)
        a = (r or {}).get("answer") or {}
        sig = a.get("significant"); sig = 0.5 if not isinstance(sig, bool) else float(sig)
        types = [t for t in (a.get("types") or []) if t in TYPES] if isinstance(a.get("types"), list) else []
        quotes = [q for q in (a.get("quotes") or []) if isinstance(q, str)] if isinstance(a.get("quotes"), list) else []
        bad = sum(not quote_ok_any(q, it) for q in quotes)
        out[cid] = [sig, len(types), len(quotes), float(bad > 0)] + [float(t in types) for t in TYPES]
    return out


def ece(p, y, bins=10):
    e, n = 0.0, len(y)
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins + (1e-9 if b == bins - 1 else 0))
        if m.any():
            e += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(e)


def selective(p, y, covs=(0.25, 0.5, 0.75)):
    conf = np.abs(p - 0.5); order = np.argsort(-conf); pred = p >= 0.5
    return {str(c): round(float((pred[order][: int(c * len(y))] == y[order][: int(c * len(y))]).mean()), 4) for c in covs}


def evaluate(X, y, make, repeats=3):
    P = np.zeros(len(y))
    for rep in range(repeats):
        P += cross_val_predict(make(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=7 + rep), method="predict_proba")[:, 1]
    P /= repeats
    pr = P >= 0.5
    return {"accuracy": round(float((pr == y).mean()), 4), "accuracy_ci": boot_acc(y, pr), "auroc": round(float(roc_auc_score(y, P)), 4),
            "ece": round(ece(P, y), 4), "selective_accuracy_at_coverage": selective(P, y)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", required=True); ap.add_argument("--records", nargs="+", required=True,
        help="name=dir pairs; each dir holds 0.json..7.json"); ap.add_argument("--out"); a = ap.parse_args()
    items = json.load(open(a.items)); by = {i["id"]: i for i in items}
    y = np.array([i["significant"] for i in items], bool)
    D = np.array([feats(i) for i in items], float)
    L = {}
    for spec in a.records:
        name, d = spec.split("=", 1)
        recs = {}
        for f in glob.glob(os.path.join(d, "*.json")):
            for r in json.load(open(f)):
                recs[r["id"]] = r
        lf = llm_feats(by, recs); L[name] = np.array([lf[i["id"]] for i in items], float)
    mk = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)),
          "boosting": lambda: GradientBoostingClassifier(random_state=7, n_estimators=150, max_depth=2, learning_rate=0.05)}
    out = {"items": len(items), "majority_baseline": round(float(max(y.mean(), 1 - y.mean())), 4), "results": {}}
    for mname, m in mk.items():
        for vname, X in [("diff_only", D)] + [(f"llm_only_{n}", L[n]) for n in L] + [(f"diff_plus_llm_{n}", np.hstack([D, L[n]])) for n in L] + \
                        [("diff_plus_both_llms", np.hstack([D] + list(L.values())))]:
            out["results"][f"{mname}/{vname}"] = evaluate(X, y, m)
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
