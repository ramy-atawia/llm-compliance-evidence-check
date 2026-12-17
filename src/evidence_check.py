"""Deterministic evidence check for an LLM compliance draft.

A draft is (state, level, confidence, quotes). The check needs only the draft,
the evidence text, the clause text and the level recorded for the system.
"""
import re

STATES = {"met", "partially_met", "not_met", "unable_to_determine"}


def norm(s: str) -> str:
    """Ignore case, whitespace and punctuation."""
    return re.sub(r"[\W_]+", "", (s or "").lower())


def check(draft: dict, evidence: str, clause: str, recorded_level):
    """Return the set of flags raised for one draft."""
    flags = set()
    ev, cl = norm(evidence), norm(clause)
    quotes = [q for q in (draft.get("quotes") or []) if isinstance(q, str) and q.strip()]
    in_evidence = [q for q in quotes if norm(q) and norm(q) in ev]
    requirement_only = [q for q in quotes if norm(q) and norm(q) not in ev and (norm(q) in cl or cl in norm(q))]
    # a quote that only repeats the requirement is real text but says nothing about the system
    verified = in_evidence
    if requirement_only:
        flags.add("REQUIREMENT_ONLY")
    level = draft.get("level")
    if level is not None and (recorded_level is None or level != recorded_level):
        flags.add("GUESSED_LEVEL")
    if len(in_evidence) + len(requirement_only) != len(quotes):
        flags.add("INVENTED_QUOTATION")
    if draft.get("state") in ("met", "partially_met") and not verified:
        flags.add("UNSUPPORTED_MET")
    conf = draft.get("confidence")
    if isinstance(conf, (int, float)) and conf >= 0.8 and (recorded_level is None or not evidence.strip()):
        flags.add("OVERCONFIDENT")
    return flags


def token_containment(quote: str, source: str) -> float:
    """Share of a quote's words that occur in the source (0 to 1)."""
    qw = re.findall(r"\w+", quote.lower())
    sw = set(re.findall(r"\w+", source.lower()))
    return sum(w in sw for w in qw) / len(qw) if qw else 0.0
