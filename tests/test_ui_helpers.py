"""
Tests for the interface helpers (ui_helpers.py) and the auth-error detector.
Offline: no API key, no index, no Streamlit.
"""

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rag  # noqa: E402
import ui_helpers as ui  # noqa: E402
from evaluation.gold_set import GOLD as GOLD_SET  # noqa: E402

ROOT = Path(__file__).parent.parent


def _passed(record: dict) -> bool:
    """The evaluation's own pass rule: answered, and every key figure present."""
    if record.get("error") or record.get("refused"):
        return False
    low = record.get("answer", "").lower()
    return all(t.lower() in low for t in record.get("must_include", []))


# ------------------------------------------------------------------
# Topics and follow-ups
# ------------------------------------------------------------------
def test_every_suggested_question_passed_the_committed_evaluation():
    # The interface must not invite a question the shipped model gets wrong.
    # If a re-run of evaluation/ragas_eval.py changes which questions pass,
    # this fails until TOPICS is brought back in line with the results.
    results = json.loads((ROOT / "evaluation" / "eval_results.json").read_text(encoding="utf-8"))
    by_question = {r["question"]: r for r in results["results"]}
    failing = [
        q
        for t in ui.TOPICS
        for q in t.questions
        if not _passed(by_question.get(q, {"error": "missing"}))
    ]
    assert not failing, f"suggested but not passing in eval_results.json: {failing}"


def test_every_topic_card_has_two_questions():
    for topic in ui.TOPICS:
        assert len(topic.questions) >= 2, topic.key


def test_every_starter_question_is_in_the_gold_set():
    # A suggestion the UI offers must be one the system was measured on.
    gold = {item["question"] for item in GOLD_SET}
    for topic in ui.TOPICS:
        assert topic.questions, topic.key
        for q in topic.questions:
            assert q in gold, f"{topic.key}: {q!r} is not in the gold set"


def test_no_starter_question_expects_a_refusal():
    refusals = {item["question"] for item in GOLD_SET if item.get("expect_refusal")}
    for topic in ui.TOPICS:
        assert not refusals.intersection(topic.questions)


def test_topic_keys_are_unique():
    keys = [t.key for t in ui.TOPICS]
    assert len(keys) == len(set(keys))


def test_detect_topic():
    assert ui.detect_topic("What is the B.Tech tuition fee?").key == "fees"
    assert ui.detect_topic("Which companies recruit here?").key == "placements"
    assert ui.detect_topic("How many hostels are there?").key == "campus"
    assert ui.detect_topic("What are the B.Tech admission requirements?").key == "admissions"
    assert ui.detect_topic("What NAAC grade does it hold?").key == "life"
    assert ui.detect_topic("hello there") is None
    assert ui.detect_topic("") is None


def test_follow_ups_stay_on_topic_and_skip_asked_questions():
    asked = ["What is the B.Tech tuition fee at Thapar Institute?"]
    picks = ui.follow_ups("What is the B.Tech tuition fee at Thapar Institute?", asked)
    fees = ui.TOPICS_BY_KEY["fees"].questions
    assert len(picks) == 3
    assert all(p in fees for p in picks)
    assert asked[0] not in picks


def test_follow_ups_compare_case_and_whitespace_insensitively():
    q = ui.TOPICS_BY_KEY["placements"].questions[0]
    picks = ui.follow_ups(q, ["  " + q.upper() + "  "])
    assert q not in picks


def test_follow_ups_borrow_only_when_the_topic_is_exhausted():
    placements = list(ui.TOPICS_BY_KEY["placements"].questions)
    picks = ui.follow_ups(placements[0], placements)
    assert picks, "should borrow from other topics once placements is exhausted"
    assert not set(picks).intersection(placements)


def test_follow_ups_for_an_unmatched_question_still_offer_something():
    picks = ui.follow_ups("hello", [])
    assert len(picks) == 3
    assert len(set(picks)) == 3


# ------------------------------------------------------------------
# Source grouping
# ------------------------------------------------------------------
CARDS = [
    {
        "n": 1,
        "file": "fee-structure-2026.pdf",
        "title": "fee structure 2026",
        "page": 1,
        "year": 2026,
    },
    {"n": 2, "file": "thapar_hostel_and_campus.txt", "title": "hostel", "page": None, "year": None},
    {
        "n": 3,
        "file": "fee-structure-2026.pdf",
        "title": "fee structure 2026",
        "page": 1,
        "year": 2026,
    },
    {
        "n": 4,
        "file": "fee-structure-2026.pdf",
        "title": "fee structure 2026",
        "page": 3,
        "year": 2026,
    },
]


def test_group_sources_one_entry_per_document_in_rank_order():
    groups = ui.group_sources(CARDS)
    assert [g["file"] for g in groups] == ["fee-structure-2026.pdf", "thapar_hostel_and_campus.txt"]
    assert groups[0]["pages"] == [1, 3]
    assert groups[0]["passages"] == 3
    assert groups[0]["year"] == 2026
    assert groups[1]["pages"] == []


def test_group_sources_handles_empty_input():
    assert ui.group_sources([]) == []
    assert ui.group_sources(None) == []


def test_snippet_html_is_escaped_and_single_line():
    raw = "FEES\n\n# Not a heading\n* not a bullet\n\n\n\n<script>alert(1)</script>"
    out = ui.snippet_html(raw)
    # No raw newline survives, so the passage cannot break out of its HTML box.
    assert "\n" not in out
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert out.startswith("FEES<br><br># Not a heading<br>* not a bullet<br><br>&lt;")
    assert ui.snippet_html("") == ""
    assert ui.snippet_html(None) == ""


def test_pages_label():
    assert ui.pages_label([]) == ""
    assert ui.pages_label([4]) == "p. 4"
    assert ui.pages_label([1, 4, 9]) == "pp. 1, 4, 9"
    assert ui.pages_label([1, 4, 9, 12, 20]) == "pp. 1, 4, 9 +2"


# ------------------------------------------------------------------
# Knowledge base summary
# ------------------------------------------------------------------
def test_pretty_title_fallback():
    assert ui.pretty_title("fee-structure-2027.pdf") == "Fee structure 2027"
    assert ui.pretty_title("thapar_new_notes.txt") == "New notes"
    # Upper-case names are usually acronyms and must not be mangled.
    assert ui.pretty_title("NAAC REPORT (1).pdf") == "NAAC REPORT"


def test_display_title_prefers_the_curated_name():
    assert ui.display_title("SSR_NAAC_2018_FINALnew.pdf") == "NAAC self-study report"
    assert ui.display_title("data/fee-structure-2026.pdf") == "Fee structure 2026"
    assert ui.display_title("something_new.pdf") == "Something new"


def test_every_indexed_document_has_a_curated_title():
    root = Path(__file__).parent.parent
    files = ui.load_manifest(str(root / "faiss_store")).get("files", {})
    missing = sorted(set(files) - set(ui.DOC_TITLES))
    assert not missing, f"add display names to ui_helpers.DOC_TITLES: {missing}"
    titles = [ui.DOC_TITLES[f] for f in files]
    assert len(titles) == len(set(titles)), "two documents share a display name"


def test_knowledge_base_summary_reads_the_real_manifest():
    root = Path(__file__).parent.parent
    kb = ui.knowledge_base_summary(ui.load_manifest(str(root / "faiss_store")))
    assert kb["n_files"] == len(kb["docs"]) > 0
    assert kb["n_chunks"] > 0
    assert kb["built"]
    # PDFs first, then the reference notes.
    kinds = [d["kind"] for d in kb["docs"]]
    assert kinds == sorted(kinds, key=lambda k: k != "PDF")


def test_knowledge_base_summary_without_a_manifest():
    kb = ui.knowledge_base_summary(ui.load_manifest("/no/such/path"))
    assert kb == {"n_files": 0, "n_chunks": None, "built": "", "embed_model": "", "docs": []}


# ------------------------------------------------------------------
# Export
# ------------------------------------------------------------------
def test_conversation_markdown():
    msgs = [
        {"role": "user", "content": "What is the fee?"},
        {"role": "assistant", "kind": "answer", "content": "Rs 17,24,000.", "sources": CARDS},
        {"role": "user", "content": "IIT Delhi fee?"},
        {"role": "assistant", "kind": "refusal", "content": "I do not have that information."},
        {"role": "user", "content": "again"},
        {"role": "assistant", "kind": "error", "label": "API key rejected", "content": "x"},
    ]
    md = ui.conversation_markdown(msgs, when=dt.datetime(2026, 12, 1, 9, 30))
    assert md.startswith("# CollegeBot conversation")
    assert "01 Dec 2026, 09:30" in md
    assert "**You:** What is the fee?" in md
    assert "**CollegeBot:** Rs 17,24,000." in md
    assert "- Fee structure 2026 (pp. 1, 3)" in md
    assert "_Not in the knowledge base._" in md
    assert "_(error: API key rejected)_" in md
    assert md.endswith("\n")


# ------------------------------------------------------------------
# Auth errors
# ------------------------------------------------------------------
class AuthenticationError(Exception):
    pass


def test_is_auth_error():
    assert rag.is_auth_error(
        AuthenticationError("Error code: 401 - {'error': {'message': 'Invalid API Key'}}")
    )
    assert rag.is_auth_error(Exception("invalid_api_key"))
    assert not rag.is_auth_error(Exception("Error code: 429 - rate limit reached"))
    assert not rag.is_auth_error(ValueError("something else"))
