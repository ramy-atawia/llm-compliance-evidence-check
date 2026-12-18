import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import decision_leg as dl, decision_score as ds


def test_rows_share_one_state_and_have_three_options():
    doc = {"id": 7, "text": "The Agreement lasts two years."}
    labels = {"nda-1": {"hypothesis": "Agreement lasts one year."}, "nda-2": {"hypothesis": "Agreement is confidential."}}
    rows = dl.cnli_rows(doc, labels)
    assert len(rows) == 2 and len({r["state"] for r in rows}) == 1 and all(len(r["options"]) == 3 for r in rows)
    assert rows[0]["id"] == "7|nda-1"


def test_aireg_row_has_five_ordered_options():
    r = dl.aireg_row({"id": "x", "doc": "d", "article_text": "A"})
    assert [o["id"] for o in r["options"]] == ["1", "2", "3", "4", "5"]


def test_temperature_fit_flattens_overconfident_logits():
    rows = [([10.0, 0.0, 0.0], 0)] * 6 + [([10.0, 0.0, 0.0], 1)] * 4   # confident, right 60% of the time
    assert ds.fit_temperature(rows) > 1.5


def test_auroc():
    assert ds.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0 and ds.auroc([0.5], [0.5]) == 0.5 and ds.auroc([], [1]) is None
