import os, sys, random
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import oversight


def test_auroc_basic():
    assert oversight.auroc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert oversight.auroc([0.1, 0.9], [1, 0]) == 0.0
    assert oversight.auroc([0.5, 0.5], [1, 0]) == 0.5


def test_canary_finds_a_stamper():
    rows = []
    for pid, follows in (("s", True), ("c", False)):
        for i in range(8):
            wrong = i < 6
            rows.append(dict(participant_id=pid, task_name="t", advice_source="ai", adv_ok=not wrong,
                             ag1=not wrong, ag2=(follows if wrong else True)))
    df = pd.DataFrame(rows)
    t = oversight.one_split(list(df.groupby("participant_id")), random.Random(1), [2])
    t = t.set_index("pid")
    assert t.loc["s", "stamper"] and not t.loc["c", "stamper"]
    assert t.loc["s", "canary_2"] == 1.0 and t.loc["c", "canary_2"] == 0.0
