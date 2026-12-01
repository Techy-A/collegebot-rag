"""
ui_helpers.py  --  Pure helpers behind the CollegeBot interface
===============================================================
Everything here is plain Python with no Streamlit import, so it is unit-tested
offline alongside the rest of the suite (tests/test_ui_helpers.py).

What lives here:

*   TOPICS -- the six areas the corpus covers, each with starter questions.
    Every starter question is a gold-set question (evaluation/gold_set.py)
    that the shipped model answered correctly in the committed evaluation
    (evaluation/eval_results.json).  tests/test_ui_helpers.py enforces this,
    so the interface never invites a question the system is known to miss.
*   follow_ups() -- related questions to offer after an answer.  Chosen by
    keyword match, deliberately without an LLM call: on the free Groq tier the
    binding limit is tokens per minute, and spending it on suggestions would
    starve the answers.
*   group_sources() -- collapse the retrieved passages into one entry per
    document, so the sources line reads as "which documents" rather than as
    eight near-identical expanders.
*   knowledge_base_summary() -- what the index actually contains, read from
    faiss_store/manifest.json, so the interface never states a count it did
    not measure.
*   conversation_markdown() -- the transcript export.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple


# ------------------------------------------------------------------
# Topics
# ------------------------------------------------------------------
@dataclass(frozen=True)
class Topic:
    key: str
    title: str
    blurb: str
    keywords: tuple
    questions: tuple = field(default_factory=tuple)


TOPICS: List[Topic] = [
    Topic(
        key="admissions",
        title="Admissions",
        blurb="Eligibility, entrance routes and the helpline",
        keywords=(
            "admission",
            "admit",
            "eligib",
            "jee",
            "apply",
            "application",
            "counselling",
            "entrance",
            "helpline",
            "reservation",
            "sc/st",
            "integrated engineering",
        ),
        questions=(
            "What are the eligibility criteria for B.Tech admission at Thapar?",
            "What is the relaxed eligibility percentage for SC/ST candidates?",
            "What is the admission helpline number for Thapar Institute?",
            "How is admission to the Integrated Engineering Programme decided?",
        ),
    ),
    Topic(
        key="fees",
        title="Fees and scholarships",
        blurb="Tuition, hostel and mess charges, financial aid",
        keywords=(
            "fee",
            "tuition",
            "cost",
            "scholarship",
            "mess charge",
            "dues",
            "payment",
            "refund",
            "financial",
            "afford",
        ),
        questions=(
            "What is the B.Tech tuition fee at Thapar Institute?",
            "What scholarships are available at Thapar Institute?",
            "What is the total cost of the B.Tech programme at Thapar?",
            "How much are hostel fees per year at Thapar?",
            "What are the annual mess charges at Thapar?",
        ),
    ),
    Topic(
        key="campus",
        title="Hostels and campus",
        blurb="Rooms, library, medical care and sports",
        keywords=(
            "hostel",
            "room",
            "library",
            "campus",
            "medical",
            "hospital",
            "sport",
            "gym",
            "facilit",
            "wifi",
            "mess",
            "accommodation",
        ),
        questions=(
            "How many hostels does Thapar Institute have?",
            "What are the library opening hours at Thapar?",
            "What room types are available in Thapar hostels?",
            "What medical facilities are available on the Thapar campus?",
            "Which sports facilities does Thapar Institute provide?",
        ),
    ),
    Topic(
        key="academics",
        title="Programmes and courses",
        blurb="Branches, degrees and how the year is structured",
        keywords=(
            "branch",
            "course",
            "programme",
            "program",
            "syllabus",
            "semester",
            "credit",
            "b.tech",
            "btech",
            "m.tech",
            "mba",
            "m.sc",
            "msc",
            "phd",
            "department",
            "curriculum",
            "academic",
            "degree",
        ),
        questions=(
            "How long is the B.Tech programme at Thapar?",
            "Does Thapar offer M.Sc programmes and in which subjects?",
            "Where are the MBA programmes at Thapar taught?",
        ),
    ),
    Topic(
        key="placements",
        title="Placements",
        blurb="Packages, recruiters and outcomes",
        keywords=(
            "placement",
            "package",
            "recruit",
            "compan",
            "salary",
            "ctc",
            "lpa",
            "internship",
            "job",
            "career",
            "hiring",
        ),
        questions=(
            "What was the average placement package at Thapar in 2025?",
            "What is the highest placement package recorded at Thapar?",
        ),
    ),
    Topic(
        key="life",
        title="About Thapar",
        blurb="History, research, startups and campus life",
        keywords=(
            "naac",
            "nirf",
            "rank",
            "established",
            "founded",
            "research",
            "patent",
            "startup",
            "incubat",
            "collaborat",
            "society",
            "societies",
            "club",
            "fest",
            "saturnalia",
            "address",
            "contact",
            "located",
        ),
        questions=(
            "In which year was Thapar Institute established?",
            "What is Saturnalia at Thapar Institute?",
            "What incubation support does Thapar offer to startups?",
            "How many patents does Thapar Institute hold?",
            "Which international universities does Thapar collaborate with?",
            "How large is the Thapar Institute campus?",
        ),
    ),
    Topic(
        key="food",
        title="Food and hangouts",
        blurb="Canteens, food courts, cafes and favourite spots",
        keywords=(
            "food",
            "canteen",
            "cafe",
            "restaurant",
            "kravings",
            "cos complex",
            "hangout",
            "eatery",
            "eateries",
            "where can i eat",
            "eat on",
            "to eat",
            "snack",
            "juice",
            "pizza",
        ),
        questions=(
            "Where can I eat on the Thapar campus?",
            "What are the most popular hangout spots for Thapar students?",
            "Which outlets are in the Kravings food court?",
            "What food outlets are in the Cos Complex?",
            "How late are the hostel night canteens open?",
            "Which restaurants are near the Thapar campus?",
        ),
    ),
    Topic(
        key="patiala",
        title="Around Patiala",
        blurb="Places to visit, markets and getting around",
        keywords=(
            "visit",
            "tourist",
            "sightseeing",
            "qila",
            "fort",
            "palace",
            "mubarak",
            "baradari",
            "moti bagh",
            "market",
            "bazaar",
            "shopping",
            "jutti",
            "railway",
            "bus stand",
            "how far",
        ),
        questions=(
            "Who built Qila Mubarak and when?",
            "Where can I buy Patiala juttis?",
            "How far is the Patiala railway station from Thapar?",
        ),
    ),
    Topic(
        key="safety",
        title="Safety and help",
        blurb="Emergency numbers, anti-ragging and counselling",
        keywords=(
            "emergency",
            "helpline",
            "ragging",
            "anti-ragging",
            "safety",
            "harassment",
            "police",
            "ambulance",
            "firearm",
            "weapon",
            "counsel",
            "mental health",
            "grievance",
        ),
        questions=(
            "What number should I call in an emergency in India?",
            "How do I contact the anti-ragging cell at Thapar?",
            "What is the national anti-ragging helpline number?",
            "Are students allowed to keep firearms on campus?",
        ),
    ),
]

TOPICS_BY_KEY: Dict[str, Topic] = {t.key: t for t in TOPICS}

# Who is asking decides which six topic cards lead; the rest sit under
# "More topics".  Every audience sees every topic, only the order changes.
AUDIENCES: Dict[str, Tuple[str, ...]] = {
    "I'm applying": (
        "admissions",
        "fees",
        "academics",
        "campus",
        "placements",
        "life",
        "patiala",
        "food",
        "safety",
    ),
    "I study here": (
        "food",
        "campus",
        "safety",
        "patiala",
        "academics",
        "life",
        "fees",
        "placements",
        "admissions",
    ),
    "I'm a parent": (
        "fees",
        "campus",
        "safety",
        "placements",
        "admissions",
        "academics",
        "life",
        "food",
        "patiala",
    ),
}
LEAD_CARDS = 6


def topics_for(audience: str) -> Tuple[List[Topic], List[Topic]]:
    """(the cards that lead, the rest) for an audience; unknown audiences get TOPICS order."""
    order = AUDIENCES.get(audience)
    ordered = [TOPICS_BY_KEY[k] for k in order] if order else list(TOPICS)
    return ordered[:LEAD_CARDS], ordered[LEAD_CARDS:]


# Questions behind the map's "Ask CollegeBot" buttons, per map view.  Held to
# the same rule as TOPICS: each one passed the committed evaluation.
MAP_QUESTIONS: Dict[str, Tuple[str, ...]] = {
    "Campus": (
        "What food outlets are in the Cos Complex?",
        "What are the most popular hangout spots for Thapar students?",
    ),
    "Food map": (
        "Which outlets are in the Kravings food court?",
        "Which restaurants are near the Thapar campus?",
    ),
    "Around Patiala": (
        "Who built Qila Mubarak and when?",
        "Where can I buy Patiala juttis?",
    ),
}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def detect_topic(text: str) -> Topic | None:
    """
    The topic whose keywords best match the text, or None if nothing matches.

    Ties go to the topic listed first in TOPICS, which keeps the result stable.
    """
    t = _norm(text)
    if not t:
        return None
    best, best_score = None, 0
    for topic in TOPICS:
        score = sum(1 for kw in topic.keywords if kw in t)
        if score > best_score:
            best, best_score = topic, score
    return best


def follow_ups(question: str, asked: Iterable[str], n: int = 3) -> List[str]:
    """
    Up to n related questions the visitor has not asked yet.

    Stays inside the matched topic.  Only when that topic has nothing left (or
    no topic matched) does it borrow from the others, in TOPICS order, so there
    is always something to offer after an answer.
    """
    seen = {_norm(q) for q in asked}
    seen.add(_norm(question))

    topic = detect_topic(question)
    ordered: List[Topic] = ([topic] if topic else []) + [t for t in TOPICS if t is not topic]

    out: List[str] = []
    for t in ordered:
        for q in t.questions:
            if _norm(q) not in seen and q not in out:
                out.append(q)
                if len(out) >= n:
                    return out
        # Only borrow from other topics when the matched one has run dry.
        if topic is not None and t is topic and len(out) >= 1:
            return out
    return out


# ------------------------------------------------------------------
# Sources
# ------------------------------------------------------------------
def group_sources(cards: List[Dict]) -> List[Dict]:
    """
    Collapse per-passage citation cards into one entry per document.

    Keeps first-retrieved order (the best-ranked document leads) and gathers
    the distinct page numbers each document contributed.
    """
    groups: Dict[str, Dict] = {}
    for c in cards or []:
        key = c.get("file") or c.get("title") or "unknown"
        g = groups.get(key)
        if g is None:
            g = groups[key] = {
                "file": c.get("file", key),
                "title": display_title(c["file"]) if c.get("file") else c.get("title", key),
                "year": c.get("year"),
                "pages": [],
                "passages": 0,
                "first": c.get("n"),
            }
        g["passages"] += 1
        page = c.get("page")
        if page and page not in g["pages"]:
            g["pages"].append(page)
    for g in groups.values():
        g["pages"].sort()
    return list(groups.values())


def pages_label(pages: List[int], limit: int = 3) -> str:
    """[1, 4, 9, 12] -> 'pp. 1, 4, 9 +1'."""
    if not pages:
        return ""
    shown = ", ".join(str(p) for p in pages[:limit])
    extra = f" +{len(pages) - limit}" if len(pages) > limit else ""
    return f"{'p.' if len(pages) == 1 else 'pp.'} {shown}{extra}"


def snippet_html(text: str) -> str:
    """
    A retrieved passage as safe, single-line HTML for st.markdown.

    Escaped so document text cannot inject markup.  Newlines become <br>
    because a blank line ends an HTML block in Markdown: everything after it
    would leave the styled box and be re-read as Markdown, so a PDF line
    starting with "#" or "*" would turn into a heading or a bullet.
    """
    escaped = html.escape((text or "").strip())
    escaped = re.sub(r"\n{3,}", "\n\n", escaped.replace("\r\n", "\n"))
    return escaped.replace("\n", "<br>")


# ------------------------------------------------------------------
# Knowledge base
# ------------------------------------------------------------------
# Readable names for the documents in data/.  Institutional filenames are
# things like "SSR_NAAC_2018_FINALnew.pdf"; a visitor should see what the
# document is.  Files not listed here fall back to pretty_title().
DOC_TITLES: Dict[str, str] = {
    "AC ODD 2025-26_UG-II, III, IV, PG.pdf": "Academic calendar, odd semester 2025-26",
    "AC-EVEN-2025-26_UG-PG.pdf": "Academic calendar, even semester 2025-26",
    "Admission to MCA program.pdf": "MCA admissions",
    "Admission to MSc programs.pdf": "M.Sc admissions",
    "Admission to PhD programs.pdf": "PhD admissions",
    "BECOURSES_SCHEME16.pdf": "B.E. course scheme (2016)",
    "Course_Scheme_and_Syllabi_eied.pdf": "EIED course scheme and syllabi",
    "Fee-Structure-2025-2.pdf": "Fee structure 2025",
    "HOSTEL FACILITIES (1).pdf": "Hostel facilities (circular 1)",
    "Hostel Facilities.pdf": "Hostel facilities (circular 2)",
    "Liberal_Arts_and_Sciences_Prospectus.pdf": "Liberal Arts and Sciences prospectus",
    "SSR_NAAC_2018_FINALnew.pdf": "NAAC self-study report",
    "THAPAR-TRINITY 22 PROSPECTUS.pdf": "Thapar-Trinity prospectus",
    "TICC Annual Report.pdf": "TICC annual report",
    "TUITION FEE AND OTHER DUES.pdf": "Tuition fee and other dues",
    "fee-structure-2026.pdf": "Fee structure 2026",
    "thapar_academics_and_programs.txt": "Academics and programmes",
    "thapar_admissions.txt": "Admissions guide",
    "thapar_fees_and_scholarships.txt": "Fees and scholarships guide",
    "thapar_hostel_and_campus.txt": "Hostels and campus guide",
    "thapar_overview_and_rankings.txt": "Overview and rankings",
    "thapar_placements.txt": "Placements guide",
    "thapar_research_and_innovation.txt": "Research and innovation",
    "thapar_student_life_and_contact.txt": "Student life and contacts",
    "thapar_campus_map_and_food.txt": "Campus map, food and hangouts",
    "patiala_places_markets_and_locality.txt": "Patiala places, markets and locality",
    "thapar_safety_and_emergency_help.txt": "Safety and emergency help",
}


def pretty_title(filename: str) -> str:
    """Fallback for unlisted files: 'fee-structure-2027.pdf' -> 'Fee structure 2027'."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"\s*\(\d+\)", "", stem)
    stem = " ".join(stem.split())
    if stem.lower().startswith("thapar "):
        stem = stem[len("thapar ") :]
    # Lower-case names get a capital; upper-case ones are usually acronyms
    # ("TICC", "NAAC") and are left alone rather than mangled.
    if stem.islower():
        stem = stem[:1].upper() + stem[1:]
    return stem


def display_title(filename: str) -> str:
    """The name a visitor sees for a source document."""
    base = os.path.basename(str(filename))
    return DOC_TITLES.get(base) or pretty_title(base)


def load_manifest(faiss_path: str) -> Dict:
    path = os.path.join(faiss_path, "manifest.json")
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def knowledge_base_summary(manifest: Dict) -> Dict:
    """
    Counts and a document list for the interface, from the ingest manifest.

    Returns empty values rather than guesses when the manifest is missing.
    """
    files = manifest.get("files") or {}
    built = manifest.get("built_at")
    built_label = ""
    if built:
        try:
            built_label = _dt.datetime.fromisoformat(built).strftime("%d %b %Y").lstrip("0")
        except ValueError:
            built_label = str(built)[:10]
    docs = [
        {
            "file": name,
            "title": display_title(name),
            "year": meta.get("effective_year"),
            "kind": "PDF" if name.lower().endswith(".pdf") else "Notes",
        }
        for name, meta in files.items()
    ]
    docs.sort(key=lambda d: (d["kind"] != "PDF", d["title"].lower()))
    return {
        "n_files": len(files),
        "n_chunks": manifest.get("n_chunks"),
        "built": built_label,
        "embed_model": (manifest.get("embed_model") or "").split("/")[-1],
        "docs": docs,
    }


# ------------------------------------------------------------------
# Conversation memory
# ------------------------------------------------------------------
# Turns the model never answered.  A blocked injection attempt must not reach
# the next prompt through CONVERSATION HISTORY, so the user message that
# triggered it is dropped together with the reply.
_UNANSWERED = ("error", "blocked", "support")


def history_for_model(messages: List[Dict]) -> List[Dict]:
    """The conversation as the model should see it: answered turns only."""
    out: List[Dict] = []
    for msg in messages:
        if msg.get("role") != "user" and msg.get("kind") in _UNANSWERED:
            if out and out[-1].get("role") == "user":
                out.pop()
            continue
        out.append(msg)
    return out


# ------------------------------------------------------------------
# Map
# ------------------------------------------------------------------
# Each view shows at most three groups: on a map every pair of colours is on
# screen together, and three is the most a categorical palette can keep apart
# for colour-blind viewers (validated against the dark basemap).  Colours
# follow the group's slot within its view.
MAP_COLORS = ([57, 135, 229], [217, 89, 38], [25, 158, 112])  # #3987e5 #d95926 #199e70

MAP_VIEWS: Dict[str, Dict] = {
    "Campus": {
        "groups": {
            "Academic": ("Academic",),
            "Hostels": ("Hostels",),
            "Facilities, sports and hangouts": ("Facilities and hangouts", "Sports"),
        },
        "zoom": 15.4,
        "center": "campus",
        "labels": False,
    },
    "Food map": {
        "groups": {
            "Food on campus": ("Food on campus",),
            "Food near campus": ("Food near campus",),
        },
        "zoom": 13.9,
        "center": "food",
        "labels": False,
    },
    "Around Patiala": {
        "groups": {
            "Places to visit": ("Places to visit",),
            "Transport and hospital": ("Transport and hospital",),
            "Thapar campus": ("__campus__",),
        },
        "zoom": 11.7,
        "center": "city",
        "labels": True,
    },
}


# The basemap.  CARTO's free tiles now carry an "API KEY REQUIRED" watermark,
# so the map draws OpenStreetMap's own raster tiles (no key; attribution
# required) and darkens them with the renderer's raster controls: brightness
# min/max swapped inverts the light tile, and the 180-degree hue rotation
# applied first cancels the hue flip.  Saturation is cut hard so the base map
# recedes and only the pins carry colour; OSM's red hospital icons would
# otherwise read as pins.  Values were chosen by rendering this exact
# transform on campus tiles.
MAP_STYLE: Dict = {
    "version": 8,
    # Needed for the place-name labels drawn on the Around Patiala view.
    "glyphs": "https://fonts.openmaptiles.org/{fontstack}/{range}.pbf",
    "sources": {
        "osm": {
            "type": "raster",
            "tiles": ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
            "tileSize": 256,
            "maxzoom": 19,
            "attribution": "(c) OpenStreetMap contributors",
        }
    },
    "layers": [
        {"id": "background", "type": "background", "paint": {"background-color": "#0e0e0e"}},
        {
            "id": "osm",
            "type": "raster",
            "source": "osm",
            "paint": {
                "raster-hue-rotate": 180,
                "raster-saturation": -0.8,
                "raster-contrast": 0.1,
                "raster-brightness-min": 0.86,
                "raster-brightness-max": 0.1,
            },
        },
    ],
}


def load_places(path: str) -> Dict:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {"places": []}


def map_rows(data: Dict, view: str) -> List[Dict]:
    """Places for one map view, each tagged with its legend group and colour."""
    spec = MAP_VIEWS[view]
    rows: List[Dict] = []
    for slot, (group, categories) in enumerate(spec["groups"].items()):
        color = MAP_COLORS[slot]
        if categories == ("__campus__",):
            c = data.get("campus_center") or {}
            if c:
                rows.append(
                    {
                        "name": "Thapar Institute (TIET)",
                        "category": "Campus",
                        "group": group,
                        "lat": c["lat"],
                        "lon": c["lon"],
                        "km_from_campus": 0.0,
                        "note": "Bhadson Road, Patiala.",
                        "color": color,
                    }
                )
            continue
        for p in data.get("places", []):
            if p["category"] in categories:
                rows.append({**p, "group": group, "color": color})
    return rows


def map_center(rows: List[Dict], data: Dict, view: str) -> Tuple[float, float]:
    """Where to centre a view: the campus for the campus map, the points' midpoint otherwise."""
    c = data.get("campus_center") or {}
    if MAP_VIEWS[view]["center"] == "campus" and c:
        return c["lat"], c["lon"]
    if not rows:
        return c.get("lat", 30.3545), c.get("lon", 76.3662)
    lats = [r["lat"] for r in rows]
    lons = [r["lon"] for r in rows]
    return (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2


# ------------------------------------------------------------------
# Export
# ------------------------------------------------------------------
def conversation_markdown(messages: List[Dict], when: _dt.datetime | None = None) -> str:
    """The visible conversation as Markdown, with the sources each answer used."""
    when = when or _dt.datetime.now()
    lines = [
        "# CollegeBot conversation",
        "",
        f"_Exported {when.strftime('%d %b %Y, %H:%M')}. Answers come from indexed "
        "documents and may be out of date; verify fees and deadlines with the institute._",
        "",
    ]
    for msg in messages:
        if msg.get("role") == "user":
            lines += [f"**You:** {msg.get('content', '')}", ""]
            continue
        kind = msg.get("kind")
        if kind == "error":
            lines += [f"**CollegeBot:** _(error: {msg.get('label', 'error')})_", ""]
            continue
        if kind == "blocked":
            lines += [
                f"**CollegeBot:** _(blocked by the safety filter)_ {msg.get('content', '')}",
                "",
            ]
            continue
        prefix = "_Not in the knowledge base._ " if kind == "refusal" else ""
        lines += [f"**CollegeBot:** {prefix}{msg.get('content', '')}", ""]
        groups = group_sources(msg.get("sources") or [])
        if groups:
            lines.append("Sources:")
            for g in groups:
                loc = pages_label(g["pages"])
                lines.append(f"- {g['title']}" + (f" ({loc})" if loc else ""))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
