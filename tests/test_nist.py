import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import nist_tasks as nt

def cat(rev_texts):
    ctls = []
    for cid, (title, st, gd) in rev_texts.items():
        ctls.append({"id": cid, "title": title, "params": [{"id": "p1", "label": "time period"}],
                     "parts": [{"id": cid + "_smt", "name": "statement", "prose": st}, {"id": cid + "_gd", "name": "guidance", "prose": gd}]})
    return {"catalog": {"groups": [{"controls": ctls}]}}

def write_oscal(d):
    for rev, texts in (("rev4", {"ac-2": ("Account Management", "Manage accounts.", "Old guidance."), "ac-3": ("Access Enforcement", "Enforce access.", "G.")}),
                       ("rev5", {"ac-2": ("Account Management", "Manage accounts within {{ insert: param, p1 }}.", "New guidance."),
                                 "ac-3": ("Access Enforcement", "Enforce access.", "G.")})):
        os.makedirs(f"{d}/{rev}/json"); json.dump(cat(texts), open(f"{d}/{rev}/json/NIST_SP-800-53_{rev}_catalog.json", "w"))

def test_ids_and_params():
    assert nt.oscal_id("ac-2.10") == "AC-2(10)" and nt.oscal_id("pm-5") == "PM-5"
    assert nt.render_param({"select": {"how-many": "one-or-more", "choice": ["a", "b"]}}) == "[Selection (one or more): a; b]"

def test_build_change_and_score():
    import openpyxl
    with tempfile.TemporaryDirectory() as d:
        write_oscal(d)
        wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Rev4 Rev5 Compared"
        ws.append(["h"]); ws.append(["ID"])
        ws.append(["AC-2", "Account Management", "", "", "", "", "Y", "Adds parameter\nChanges discussion", ""])
        ws.append(["AC-3", "Access Enforcement", "", "", "", "", "N", "N", ""])
        ws.append(["AC-4", "Info Flow", "", "", "", "", "Y", "New base control", ""])
        wb.save(f"{d}/w.xlsx")
        class A: workbook = f"{d}/w.xlsx"; oscal = d; out = f"{d}/i.json"
        nt.build_change(A)
        items = {i["id"]: i for i in json.load(open(f"{d}/i.json"))}
        assert set(items) == {"AC-2", "AC-3"} and items["AC-2"]["types"] == ["Adds parameter", "Changes discussion"]
        assert "[Assignment: time period]" in items["AC-2"]["new"]["statement"]
        recs = [{"id": "AC-2", "parsed": True, "answer": {"significant": True, "types": ["Adds parameter"], "quotes": ["within [Assignment: time period]"]}},
                {"id": "AC-3", "parsed": True, "answer": {"significant": True, "types": ["Changes title"], "quotes": ["made up words"]}}]
        s = nt.score_change(items, recs)
        assert s["significance_accuracy"] == 0.5 and s["invented_quote_rate"] == 0.5 and s["accuracy_accepted"] == 1.0 and s["wrong_caught"] == 1.0

def test_score_map():
    items = {"ID.AM-1": {"id": "ID.AM-1", "gold": ["CM-8", "PM-5"], "candidates": [
        {"id": "CM-8", "title": "System Component Inventory", "statement": "Develop and document an inventory of system components"},
        {"id": "AC-2", "title": "Account Management", "statement": "Manage accounts"},
        {"id": "PM-5", "title": "System Inventory", "statement": "Develop and update an inventory of organizational systems"}]}}
    recs = [{"id": "ID.AM-1", "parsed": True, "answer": {"controls": [{"id": "CM-8", "quote": "inventory of system components"},
                                                                      {"id": "AC-2", "quote": "invented text"}]}}]
    s = nt.score_map(items, recs)
    assert s["llm"]["precision"] == 0.5 and s["llm_checked"]["precision"] == 1.0 and s["llm_checked"]["recall"] == 0.5
    assert s["bm25_top1"]["precision"] == 1.0 and s["candidate_recall_ceiling"] == 1.0


def test_score_map_uses_record_candidates():
    items = {"X.Y-1": {"id": "X.Y-1", "gold": ["PM-5"], "candidates": [{"id": "AC-2", "title": "t", "statement": "s"}]}}
    rec = {"id": "X.Y-1", "parsed": True, "candidates": [{"id": "PM-5", "title": "System Inventory", "statement": "an inventory of systems"}],
           "answer": {"controls": [{"id": "PM-5", "quote": "inventory of systems"}]}}
    s = nt.score_map(items, [rec])
    assert s["llm_checked"]["f1"] == 1.0 and s["candidate_recall_ceiling"] == 1.0
