"""Non-LLM baseline for the SP 800-53 change task: text-difference features + cross-validated classifiers.
Features come only from the old and new text of a control (no labels). Reports the same measures as score_change for the
significance decision (accuracy with bootstrap interval, balanced accuracy, AUROC) and macro F1 over change types."""
import argparse, difflib, json, re
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TYPES = ["Changes title", "Changes control text", "Adds control text", "Adds parameter", "Changes parameter",
         "Removes parameter", "Adds discussion", "Changes discussion"]


def toks(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).split()


def feats(it):
    o, n = it["old"], it["new"]
    f = []
    for k in ("title", "statement", "discussion"):
        a, b = toks(o[k]), toks(n[k])
        sa, sb = set(a), set(b)
        f += [len(a), len(b), len(b) - len(a), (len(b) + 1) / (len(a) + 1),
              len(sa & sb) / max(1, len(sa | sb)), difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0,
              len(sb - sa), len(sa - sb), float(a == b), float(not a), float(not b)]
    for k in ("statement",):
        f += [(o[k] or "").count("[Assignment") , (n[k] or "").count("[Assignment"), (o[k] or "").count("[Selection"), (n[k] or "").count("[Selection")]
    return f


def boot_acc(y, p, reps=2000, seed=7):
    r = np.random.RandomState(seed); n = len(y); v = []
    for _ in range(reps):
        i = r.randint(0, n, n); v.append((y[i] == p[i]).mean())
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", required=True); ap.add_argument("--out"); a = ap.parse_args()
    items = json.load(open(a.items))
    X = np.array([feats(i) for i in items], float); y = np.array([i["significant"] for i in items], bool)
    skf = StratifiedKFold(5, shuffle=True, random_state=7)
    out = {"items": len(items), "majority_baseline": round(float(max(y.mean(), 1 - y.mean())), 4), "models": {}}
    mk = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
          "boosting": lambda: GradientBoostingClassifier(random_state=7)}
    for name, m in mk.items():
        prob = cross_val_predict(m(), X, y, cv=skf, method="predict_proba")[:, 1]; p = prob >= 0.5
        tpr, tnr = p[y].mean(), (~p[~y]).mean()
        out["models"][name] = {"accuracy": round(float((p == y).mean()), 4), "accuracy_ci": boot_acc(y, p), "balanced_accuracy": round(float((tpr + tnr) / 2), 4),
                               "auroc": round(float(roc_auc_score(y, prob)), 4)}
        f1s = {}
        for t in TYPES:
            yt = np.array([t in i["types"] for i in items])
            if yt.sum() < 5:
                f1s[t] = None; continue
            pt = cross_val_predict(mk[name](), X, yt, cv=StratifiedKFold(5, shuffle=True, random_state=7))
            f1s[t] = round(float(f1_score(yt, pt)), 4)
        v = [x for x in f1s.values() if x is not None]
        out["models"][name]["types_f1"] = f1s; out["models"][name]["types_macro_f1"] = round(float(np.mean(v)), 4)
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
