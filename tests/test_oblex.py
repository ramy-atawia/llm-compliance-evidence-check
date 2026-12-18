import json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import oblex

PAGE = {"document_name": "d.pdf", "page_index": 0, "text": "A bank shall file a report when it receives cash over $10,000. The Secretary may issue rules.",
        "tokens": [], "dataset_name": "main",
        "obligations": [{"id": "ob1", "text": "A bank", "category": "HOLDER"}, {"id": "ob1", "text": "shall", "category": "TYPE"},
                        {"id": "ob1", "text": "file a report", "category": "CONSEQUENT"},
                        {"id": "ob2", "text": "The Secretary", "category": "HOLDER"}, {"id": "ob2", "text": "may", "category": "TYPE"}]}


def write(tmp):
    p = os.path.join(tmp, "t.jsonl"); open(p, "w").write(json.dumps(PAGE) + "\n"); return p


def rec(obs):
    return {"doc": "d.pdf", "page": 0, "parsed": True, "obligations": obs}


def test_perfect_prediction_scores_one():
    with tempfile.TemporaryDirectory() as t:
        pg = oblex.load(write(t))[0]
        obs = [dict(holder="A bank", type="shall", antecedent="", consequent="file a report", beneficiary=""),
               dict(holder="The Secretary", type="may", antecedent="", consequent="", beneficiary="")]
        r = oblex.agg([(pg, rec(obs))], False, False)
        assert r["micro"]["f1"] == 1.0


def test_invented_part_is_found_and_dropped_when_checked():
    with tempfile.TemporaryDirectory() as t:
        pg = oblex.load(write(t))[0]
        bad = dict(holder="A bank", type="shall", antecedent="", consequent="freeze the account", beneficiary="")
        assert oblex.invented(bad, pg["text"]) == ["consequent"]
        assert oblex.agg([(pg, rec([bad]))], False, True)["micro"]["precision"] == 0.0
        assert oblex.agg([(pg, rec([bad]))], False, False)["micro"]["precision"] == round(2 / 3, 4)


def test_loose_match_needs_half_overlap():
    assert oblex.match(["file a report now"], ["file a report"], True) == 1
    assert oblex.match(["file a report now"], ["file a report"], False) == 0
    assert oblex.match(["hello"], ["file a report"], True) == 0


def test_parse_rejects_bad_json():
    assert oblex.parse("nope") is None
    assert oblex.parse('{"obligations": [{"holder": "x", "type": 3}]}') == [dict(holder="x", type="", antecedent="", consequent="", beneficiary="")]
