import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import aireg
ITEM = {"id": "x", "use": 1, "kind": "violation", "human_median": 2.0, "doc": "The team reviews risks every quarter.", "article_text": "A risk system shall exist."}


def ev(score, quotes, conf=0.5):
    return aireg.evaluate({"parsed": True, "draft": {"score": score, "confidence": conf, "quotes": quotes}}, ITEM)


def test_real_quote_and_close_score_is_accepted_and_right():
    r = ev(2, ["The team reviews risks every quarter"])
    assert r["accepted"] and r["exact"] and not r["wrong"]


def test_invented_quote_with_high_score_is_rejected_and_wrong():
    r = ev(5, ["Risks are reviewed monthly by an external board"])
    assert not r["accepted"] and r["invented"] == 1 and r["wrong"]


def test_real_quote_but_far_score_passes_the_check():
    r = ev(5, ["The team reviews risks every quarter"])
    assert r["accepted"] and r["wrong"]


def test_bad_score_is_wrong_and_rejected():
    assert aireg.evaluate({"parsed": True, "draft": {"score": "n/a"}}, ITEM)["wrong"]


def test_spearman():
    assert abs(aireg.spearman([1, 2, 3, 4], [1, 2, 3, 4]) - 1) < 1e-9 and abs(aireg.spearman([1, 2, 3], [3, 2, 1]) + 1) < 1e-9
