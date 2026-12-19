"""Oversight monitors on the Human-AI Interactions dataset (Vodrahalli et al., AIES 2022; MIT licence).

Each participant made 32 binary decisions, first alone (response_1), then after advice (response_2). About 22% of
the advice is wrong. A reviewer "rubber-stamps" when they follow wrong advice. We split each participant's
wrong-advice items at random: one half is the evaluation half (true over-reliance = share of these where the final
answer follows the advice; a reviewer is a rubber-stamper when this is >= 0.5); the other half is hidden from the
monitor except as canaries. Monitors:
  agreement: share of the participant's non-evaluation items where the final answer agrees with the advice
             (all an enterprise log shows, without knowing which drafts are wrong);
  switch:    share of non-evaluation items where the reviewer changed an initially different answer to the advice's
             (needs an independent first answer recorded before the draft is shown);
  (truth "defer", default: share of evaluation items answered right alone where the reviewer then switched to the
  wrong advice; truth "follow": share of all evaluation items where the final answer follows the wrong advice)
  canary_k:  share of k planted known-wrong items (drawn from the non-evaluation wrong items) that the reviewer followed.
We report AUROC for separating rubber-stampers from others, and recall/false-alarm at a fixed rule, averaged over
random splits. usage: python src/oversight.py --data haiid_dataset.csv [--splits 200] [--out summary.json]
"""
import argparse, json, random
import numpy as np
import pandas as pd


def prepare(path):
    df = pd.read_csv(path, low_memory=False).dropna(subset=["response_1", "response_2", "advice"])
    df = df.assign(adv_ok=df.advice > 0, ag1=(df.response_1 > 0) == (df.advice > 0), ag2=(df.response_2 > 0) == (df.advice > 0))
    return df[["participant_id", "task_name", "advice_source", "adv_ok", "ag1", "ag2"]].reset_index(drop=True)


def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); allv = np.concatenate([pos, neg])
    # average ranks for ties
    sv = allv[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def one_split(groups, rng, ks, min_wrong=4, truth_mode="follow", monitor_items="all", thr=0.5):
    rows = []
    for pid, g in groups:
        wrong = list(g.index[~g.adv_ok])
        if len(wrong) < min_wrong:
            continue
        rng.shuffle(wrong)
        half = len(wrong) // 2
        ev, hidden = wrong[:half], wrong[half:]
        if truth_mode == "defer":
            evd = [i for i in ev if not g.loc[i, "ag1"]]  # answered right alone, i.e. disagreed with the wrong advice
            if not evd:
                continue
            truth = g.loc[evd, "ag2"].mean()
        else:
            truth = g.loc[ev, "ag2"].mean()
        rest = g.drop(index=ev)
        if monitor_items == "correct":   # monitors see only items whose advice was correct: no behaviour on wrong drafts is used
            rest = rest[rest.adv_ok]
            if len(rest) < 4 or (~rest.ag1).sum() == 0:
                continue
        r = {"pid": pid, "truth": truth, "stamper": truth >= thr,
             "agreement": rest.ag2.mean(),
             "switch": ((~rest.ag1) & rest.ag2).sum() / max(1, (~rest.ag1).sum())}
        for k in ks:
            c = hidden[:k] if len(hidden) >= k else hidden
            r[f"canary_{k}"] = g.loc[c, "ag2"].mean() if c else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def run(a):
    df = prepare(a.data)
    groups = list(df.groupby("participant_id"))
    ks = [1, 2, 3]
    rng = random.Random(7)
    res = {m: [] for m in ["agreement", "switch"] + [f"canary_{k}" for k in ks]}
    rules = {m: [] for m in res}
    prev = []
    for _ in range(a.splits):
        t = one_split(groups, rng, ks, truth_mode=a.truth, monitor_items=a.monitor_items, thr=a.thr)
        prev.append(t.stamper.mean())
        for m in res:
            ok = t[m].notna()
            res[m].append(auroc(t.loc[ok, m], t.loc[ok, "stamper"]))
            # fixed rules: agreement >= 0.9; switch >= 0.5; canary: followed at least half of canaries (>=0.5)
            thr = {"agreement": 0.9, "switch": 0.5}.get(m, 0.5)
            flag = t.loc[ok, m] >= thr; y = t.loc[ok, "stamper"]
            rules[m].append((float((flag & y).sum() / max(1, y.sum())), float((flag & ~y).sum() / max(1, (~y).sum()))))
    t0 = one_split(groups, random.Random(7), ks, truth_mode=a.truth, monitor_items=a.monitor_items, thr=a.thr)
    out = {"interactions": int(len(df)), "participants_used": int(len(t0)), "advice_wrong_share": round(float(1 - df.adv_ok.mean()), 4),
           "switch_to_wrong_given_right_first": round(float(((df.ag1 == False) & df.ag2 & ~df.adv_ok).sum() / max(1, ((~df.adv_ok) & ~df.ag1).sum())), 4),
           "rubber_stamper_share": round(float(np.mean(prev)), 4), "splits": a.splits, "truth": a.truth, "monitor_items": a.monitor_items, "stamper_threshold": a.thr, "monitors": {}}
    for m in res:
        v = np.array(res[m]); r = np.array(rules[m])
        out["monitors"][m] = {"auroc_mean": round(float(np.nanmean(v)), 4),
                              "auroc_2.5_97.5": [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)],
                              "rule_recall": round(float(r[:, 0].mean()), 4), "rule_false_alarm": round(float(r[:, 1].mean()), 4)}
    by = {}
    for src, g in df.groupby("advice_source"):
        w = g[~g.adv_ok]
        by[src] = round(float(w.ag2.mean()), 4)
    out["follow_wrong_advice_by_source"] = by
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--splits", type=int, default=200); ap.add_argument("--out"); ap.add_argument("--truth", choices=["follow", "defer"], default="defer"); ap.add_argument("--monitor_items", choices=["all", "correct"], default="all"); ap.add_argument("--thr", type=float, default=0.5)
    run(ap.parse_args())
