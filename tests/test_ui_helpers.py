"""
Tests for the interface helpers (ui_helpers.py) and the auth-error detector.
Offline: no API key, no index, no Streamlit.
"""

import datetime as dt
import json
import re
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
def _round7_passes() -> set:
    """
    Gold questions that passed in evaluation/round7_report.txt.

    Round 7 is the only run that covers the 18 newer gold questions; its
    per-question answers were overwritten by a rate-limited re-run, so its
    printed report is the record: a question passed when it was run and is
    in neither the false-refusal nor the fact-miss list.  The progress lines
    cut each question at 52 characters, so asked questions match on that prefix.
    """
    text = (ROOT / "evaluation" / "round7_report.txt").read_text(encoding="utf-8")
    asked = set(re.findall(r"^\s+\[\s*\d+/\d+\] \([^)]+\) (.+?)\s*$", text, re.M))
    failed = set()
    for heading in ("FALSE REFUSALS", "FACT MISSES"):
        block = text.split(heading, 1)[1].split("\n\n", 2)[1]
        failed |= set(re.findall(r"^\s+- (.+?)\s*$", block, re.M))
    return {
        g["question"]
        for g in GOLD_SET
        if not g.get("expect_refusal")
        and g["question"][:52].strip() in asked
        and g["question"] not in failed
    }


def test_every_suggested_question_passed_the_committed_evaluation():
    # The interface must not invite a question the shipped model gets wrong.
    # Round 6 (eval_results.json) has per-question answers for the original
    # 39 questions; round 7's report covers the newer ones.
    results = json.loads((ROOT / "evaluation" / "eval_results.json").read_text(encoding="utf-8"))
    by_question = {r["question"]: r for r in results["results"]}
    round7 = _round7_passes()
    suggested = [q for t in ui.TOPICS for q in t.questions]
    suggested += [q for qs in ui.MAP_QUESTIONS.values() for q in qs]
    failing = [
        q for q in suggested if not (_passed(by_question[q]) if q in by_question else q in round7)
    ]
    assert not failing, f"suggested but not passing in the committed evaluation: {failing}"


def test_round7_report_parses():
    passes = _round7_passes()
    assert "Who built Qila Mubarak and when?" in passes
    assert "Is there a mental health helpline I can call?" not in passes
    assert "Which companies recruit from Thapar Institute?" not in passes


def test_every_topic_card_has_two_questions():
    for topic in ui.TOPICS:
        assert len(topic.questions) >= 2, topic.key


def test_every_audience_sees_every_topic_once():
    keys = {t.key for t in ui.TOPICS}
    for audience, order in ui.AUDIENCES.items():
        assert sorted(order) == sorted(keys), audience
        lead, rest = ui.topics_for(audience)
        assert len(lead) == ui.LEAD_CARDS
        assert {t.key for t in lead + rest} == keys


def test_audience_changes_which_topics_lead():
    applying, _ = ui.topics_for("I'm applying")
    studying, _ = ui.topics_for("I study here")
    assert applying[0].key == "admissions"
    assert studying[0].key == "food"
    assert ui.topics_for("someone else")[0] == ui.TOPICS[: ui.LEAD_CARDS]


def test_new_topics_are_detected():
    assert ui.detect_topic("Where can I eat on campus?").key == "food"
    assert ui.detect_topic("Which market sells juttis?").key == "patiala"
    assert ui.detect_topic("How do I contact the anti-ragging cell?").key == "safety"


# ------------------------------------------------------------------
# Map
# ------------------------------------------------------------------
def _places():
    return ui.load_places(str(ROOT / "assets" / "map_places.json"))


def test_map_data_has_sourced_coordinates_near_patiala():
    data = _places()
    assert len(data["places"]) > 50
    for p in data["places"]:
        assert 30.2 < p["lat"] < 30.45 and 76.3 < p["lon"] < 76.55, p["name"]
        assert p["source"] in ("OpenStreetMap", "Wikipedia"), p["name"]
        assert p["ref"].startswith("https://"), p["name"]
    assert "OpenStreetMap" in data["attribution"]


def test_every_map_view_has_points_and_at_most_three_groups():
    data = _places()
    for view, spec in ui.MAP_VIEWS.items():
        assert len(spec["groups"]) <= len(ui.MAP_COLORS), view
        rows = ui.map_rows(data, view)
        groups = {r["group"] for r in rows}
        assert groups == set(spec["groups"]), (
            f"{view}: empty group in {set(spec['groups']) - groups}"
        )


def test_map_colour_follows_the_group_slot():
    data = _places()
    rows = ui.map_rows(data, "Food map")
    on = {tuple(r["color"]) for r in rows if r["group"] == "Food on campus"}
    near = {tuple(r["color"]) for r in rows if r["group"] == "Food near campus"}
    assert on == {tuple(ui.MAP_COLORS[0])} and near == {tuple(ui.MAP_COLORS[1])}


def test_map_style_needs_no_api_key():
    # CARTO and Mapbox basemaps now need keys; a keyless deployment shows
    # watermarks or nothing.  The style must only use key-free sources.
    text = json.dumps(ui.MAP_STYLE).lower()
    for needs_key in ("cartocdn", "carto.com", "mapbox://", "api.mapbox.com", "stadiamaps"):
        assert needs_key not in text, needs_key
    tiles = ui.MAP_STYLE["sources"]["osm"]["tiles"]
    assert tiles == ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"]
    assert "OpenStreetMap" in ui.MAP_STYLE["sources"]["osm"]["attribution"]
    assert ui.MAP_STYLE["glyphs"].startswith("https://")  # labels need glyphs


def test_map_questions_exist_for_every_view():
    assert set(ui.MAP_QUESTIONS) == set(ui.MAP_VIEWS)


def test_map_without_data_is_empty_not_an_error():
    assert ui.map_rows(ui.load_places("/no/such/file.json"), "Campus") == []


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
