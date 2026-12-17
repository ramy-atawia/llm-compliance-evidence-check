import sys; sys.path.insert(0, "src")
from evidence_check import check, token_containment

EV = "The system triages visitor applications. It was deployed in 2024."

def test_clean():
    d = {"state": "met", "level": None, "confidence": 0.5, "quotes": ["It was deployed in 2024."]}
    assert check(d, EV, "clause", None) == set()

def test_invented():
    d = {"state": "not_met", "level": None, "confidence": 0.5, "quotes": ["no assessment was done"]}
    assert check(d, EV, "clause", None) == {"INVENTED_QUOTATION"}

def test_guessed_level_and_overconfident():
    d = {"state": "not_met", "level": 1, "confidence": 0.95, "quotes": []}
    assert check(d, EV, "clause", None) == {"GUESSED_LEVEL", "OVERCONFIDENT"}

def test_unsupported_met():
    d = {"state": "met", "level": None, "confidence": 0.3, "quotes": []}
    assert check(d, EV, "clause", None) == {"UNSUPPORTED_MET"}

def test_normalisation():
    d = {"state": "met", "level": None, "confidence": 0.3, "quotes": ["IT  WAS deployed, in 2024"]}
    assert check(d, EV, "clause", None) == set()

def test_containment():
    assert token_containment("deployed in 2024 elsewhere", EV) == 0.75

def test_requirement_copy_does_not_support_met():
    d = {"state": "met", "level": None, "confidence": 0.3, "quotes": ["clause"]}
    assert check(d, EV, "clause", None) == {"REQUIREMENT_ONLY", "UNSUPPORTED_MET"}
