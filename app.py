"""
app.py  --  CollegeBot : grounded college assistant (Streamlit UI)
==================================================================
This file is presentation only.  Retrieval, prompting and generation live in
rag.py so the evaluation harness exercises the same code path the user sees.
Pure interface logic (topics, follow-ups, source grouping, export) lives in
ui_helpers.py, where it is unit-tested.

Two rules this UI is built around:

1.  Never render model or document text as HTML.  Message bodies go through
     st.markdown() without unsafe_allow_html, so a question containing "<" or a
     PDF chunk containing markup cannot inject anything.  Chrome that does use
     unsafe_allow_html interpolates only html.escape()'d values.
2.  Never assert something the system did not do.  The status pill reflects a
     real health check, the model chip names the model that actually answered,
     a refusal is styled as a refusal, knowledge-base counts come from the
     ingest manifest, and heuristic scores are labelled as heuristics rather
     than presented as verified metrics.
"""

import html
import os
import time
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="CollegeBot · Thapar Institute assistant",
    page_icon="🎓",
    layout="wide",
    # "auto": open on desktop, collapsed on phones where it would cover the chat.
    initial_sidebar_state="auto",
)


def _export_secrets_to_env() -> None:
    """
    Make Streamlit Cloud secrets visible to code that reads os.environ.

    rag.py and llm_factory.py are deliberately Streamlit-free (the evaluation
    harness imports them), so they read configuration from the environment.
    On Streamlit Community Cloud the key lives in st.secrets instead.  Copy the
    root-level values across before those modules are imported; a value that is
    already set in the real environment wins.
    """
    try:
        items = dict(st.secrets)
    except Exception:  # noqa: BLE001 - no secrets.toml locally is normal
        return
    for key, value in items.items():
        if isinstance(value, (str, int, float, bool)) and not os.environ.get(key):
            os.environ[key] = str(value)


_export_secrets_to_env()

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=False)

import rag
import safety
import ui_helpers as ui
from llm_factory import LABELS, available_models, fallback_choices, get_llm
from prompts import REFUSAL_TEXT, is_refusal

rag.configure_logging()

FAISS_PATH = os.getenv("FAISS_PATH", "./faiss_store")
PLACES_PATH = str(Path(__file__).parent / "assets" / "map_places.json")
CHAT_VIEW, MAP_VIEW = "Ask CollegeBot", "Campus & city map"


# ------------------------------------------------------------------
# Styling and cached resources
# ------------------------------------------------------------------
CSS_PATH = Path(__file__).parent / "assets" / "style.css"
MANIFEST_PATH = Path(FAISS_PATH) / "manifest.json"


def _mtime(path) -> float:
    """A cache key that changes when the file does.

    Streamlit Cloud applies a git push by re-running the script in the same
    process, so a cache keyed on a path alone keeps serving the old file (this
    is how a stylesheet update once failed to reach the live site).  Keying on
    the modification time picks up the new file on the next run.
    """
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


@st.cache_data(max_entries=1)
def load_css(version: float) -> str:
    return CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""


# Keyed on the store path and the index's build time.  Model choice and
# temperature are NOT part of the key, so changing them never reloads the
# index; no conversation state is created in here, so nothing is shared
# between sessions; and max_entries=1 frees the old index after a rebuild.
@st.cache_resource(show_spinner=False, max_entries=1)
def get_store(faiss_path: str, version: float):
    return rag.load_corpus(faiss_path)


@st.cache_data(max_entries=1)
def get_kb(faiss_path: str, version: float) -> dict:
    return ui.knowledge_base_summary(ui.load_manifest(faiss_path))


@st.cache_data(max_entries=1)
def get_places(path: str, version: float) -> dict:
    return ui.load_places(path)


st.markdown(f"<style>{load_css(_mtime(CSS_PATH))}</style>", unsafe_allow_html=True)

kb = get_kb(FAISS_PATH, _mtime(MANIFEST_PATH))
models = available_models()

for key, default in (
    ("messages", []),
    ("pending", None),
    ("next_id", 1),
    ("view", CHAT_VIEW),
):
    if key not in st.session_state:
        st.session_state[key] = default


# ------------------------------------------------------------------
# Session helpers (used as button callbacks, which run before the rerun)
# ------------------------------------------------------------------
def ask(question: str) -> None:
    st.session_state.pending = question
    st.session_state.view = CHAT_VIEW


def set_feedback(msg_id: int, value: str) -> None:
    for m in st.session_state.messages:
        if m.get("id") == msg_id:
            m["feedback"] = value
            topic = ui.detect_topic(m.get("question", ""))
            # Value and topic only: questions can be personal, so they stay out
            # of the logs.
            rag.log.info("feedback value=%s topic=%s", value, topic.key if topic else "none")
            break


def new_conversation() -> None:
    # Session-scoped only.  Never st.cache_resource.clear(), which is
    # process-global and would evict the index for every other visitor.
    st.session_state.messages = []
    st.session_state.pending = None


def new_id() -> int:
    n = st.session_state.next_id
    st.session_state.next_id = n + 1
    return n


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="cb-brand">CollegeBot</div>'
        '<div class="cb-brand-sub">Thapar Institute assistant</div>',
        unsafe_allow_html=True,
    )
    status_slot = st.empty()

    st.radio(
        "View",
        (CHAT_VIEW, MAP_VIEW),
        key="view",
        label_visibility="collapsed",
    )

    st.markdown("---")

    if models:
        model_choice = st.selectbox(
            "Model",
            options=models,
            format_func=lambda m: LABELS.get(m, m),
            help="Only backends that are actually configured are listed.",
        )
    else:
        model_choice = None
        st.markdown(
            '<div class="cb-side-note"><b>No model configured.</b> Add a free '
            "<code>GROQ_API_KEY</code> to <code>.env</code> locally, or to the app's "
            "Secrets on Streamlit Cloud.</div>",
            unsafe_allow_html=True,
        )

    show_sources = st.toggle("Show sources", value=True)

    with st.expander("Advanced"):
        temperature = st.slider(
            "Temperature",
            0.0,
            1.0,
            0.05,
            0.05,
            help="Keep low for factual accuracy. Does not reload the index.",
        )
        show_metrics = st.toggle(
            "Heuristic self-check",
            value=False,
            help="Fast keyword-overlap approximations. Not verified metrics.",
        )
        mode = "hybrid dense+BM25 (RRF)" if rag.USE_HYBRID else "dense MMR"
        st.caption(f"Retrieval: {mode}, k={rag.RETRIEVAL_K}, fetch_k={rag.RETRIEVAL_FETCH_K}")
        if rag.USE_RERANKER:
            st.caption("Cross-encoder reranking: on")

    st.markdown("---")

    st.button("Start a new chat", on_click=new_conversation, use_container_width=True)
    # Filled at the end of the run, so the transcript includes the turn that
    # was just answered.
    export_slot = st.empty()

    if kb["docs"]:
        with st.expander(f"Knowledge base · {kb['n_files']} documents"):
            rows = "".join(
                '<div class="cb-kb-row">'
                f'<span class="cb-kb-title">{html.escape(d["title"])}</span>'
                f'<span class="cb-kb-tag">{html.escape(str(d["year"] or d["kind"]))}</span>'
                "</div>"
                for d in kb["docs"]
            )
            st.markdown(f'<div class="cb-kb">{rows}</div>', unsafe_allow_html=True)

    with st.expander("How it works"):
        st.markdown(
            '<ol class="cb-steps">'
            "<li><b>Search.</b> Your question is matched against every indexed passage "
            "two ways: by meaning (FAISS embeddings) and by exact words (BM25).</li>"
            "<li><b>Fuse.</b> Reciprocal Rank Fusion merges both rankings and keeps the "
            f"top {rag.RETRIEVAL_K} passages.</li>"
            "<li><b>Answer.</b> The model is told to answer only from those passages, "
            "quote figures exactly and prefer the most recent year.</li>"
            "<li><b>Show the work.</b> Every answer lists its source documents. If the "
            "passages do not cover the question, CollegeBot says so instead of guessing.</li>"
            "</ol>",
            unsafe_allow_html=True,
        )

    with st.expander("Safety filters"):
        st.markdown(
            '<ol class="cb-steps">'
            "<li><b>Question check.</b> Attempts to rewrite CollegeBot's instructions "
            "and requests to cause harm are blocked. Messages that sound like a crisis "
            "get helpline numbers instead of a search.</li>"
            "<li><b>Personal data.</b> Phone numbers, emails, Aadhaar, PAN and card "
            "numbers are removed before the question is searched or sent to the model.</li>"
            "<li><b>Second opinion.</b> Llama Prompt Guard 2 scores each question for "
            "injection and jailbreak attempts.</li>"
            "<li><b>Passage check.</b> Retrieved text that tries to give instructions is "
            "dropped before it reaches the model.</li>"
            "<li><b>Answer check.</b> Phone numbers, emails and links that are not in the "
            "sources are removed, so CollegeBot never hands out an invented helpline.</li>"
            "</ol>",
            unsafe_allow_html=True,
        )

    foot = []
    if kb["n_chunks"]:
        foot.append(f"{kb['n_chunks']:,} indexed passages")
    if kb["built"]:
        foot.append(f"index built {html.escape(kb['built'])}")
    foot.append(f"{html.escape(kb['embed_model'] or 'MiniLM-L6-v2')} + BM25")
    st.markdown(f'<div class="cb-footnote">{"<br>".join(foot)}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------
# Masthead (rendered before the index loads, so a cold start is not blank)
# ------------------------------------------------------------------
model_label = LABELS.get(model_choice, model_choice or "No model configured")
on_map = st.session_state.view == MAP_VIEW
masthead_sub = (
    "Campus map, food map and places to visit around Patiala"
    if on_map
    else "Answers about Thapar Institute, drawn from official documents, with sources"
)
st.markdown(
    f"""
<div class="cb-masthead">
  <div>
    <div class="cb-masthead-title">CollegeBot</div>
    <div class="cb-masthead-sub">{masthead_sub}</div>
  </div>
  <span class="cb-chip">{html.escape(str(model_label))}</span>
</div>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Rendering helpers
# ------------------------------------------------------------------
def render_sources(cards: list) -> None:
    groups = ui.group_sources(cards)
    if not groups:
        return
    chips = "".join(
        '<span class="cb-src">'
        f'<span class="cb-src-title">{html.escape(g["title"])}</span>'
        + (
            f'<span class="cb-src-loc">{html.escape(ui.pages_label(g["pages"]))}</span>'
            if g["pages"]
            else ""
        )
        + (f'<span class="cb-src-year">{g["year"]}</span>' if g.get("year") else "")
        + "</span>"
        for g in groups
    )
    noun = "document" if len(groups) == 1 else "documents"
    st.markdown(
        f'<div class="cb-cite-head">Sources · {len(groups)} {noun}</div>'
        f'<div class="cb-srcs">{chips}</div>',
        unsafe_allow_html=True,
    )
    with st.expander(f"Read the {len(cards)} retrieved passages"):
        for c in cards:
            page = f" &middot; page {c['page']}" if c.get("page") else ""
            year = f" &middot; {c['year']}" if c.get("year") else ""
            st.markdown(
                f'<div class="cb-cite-file"><span class="cb-cite-n">{c["n"]}</span> '
                f'{html.escape(c["file"])}<span class="cb-cite-page">{page}{year}</span></div>'
                f'<div class="cb-snippet">{ui.snippet_html(c["snippet"])}</div>',
                unsafe_allow_html=True,
            )


def render_metrics(scores: dict) -> None:
    if not scores:
        return
    tiles = "".join(
        f'<div class="cb-metric"><div class="cb-metric-v">{scores.get(k, 0):.0%}</div>'
        f'<div class="cb-metric-l">{lbl}</div>'
        f'<div class="cb-metric-bar"><div class="cb-metric-fill" '
        f'style="width:{min(100, scores.get(k, 0) * 100):.0f}%"></div></div></div>'
        for k, lbl in (
            ("faithfulness", "Grounding"),
            ("answer_relevance", "Relevance"),
            ("context_precision", "Precision"),
        )
    )
    st.markdown(f'<div class="cb-metrics">{tiles}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cb-caveat">Fast keyword-overlap heuristics for sanity-checking '
        "only &mdash; not verified RAGAS metrics.</div>",
        unsafe_allow_html=True,
    )


def render_meta(msg: dict) -> None:
    bits = []
    if msg.get("latency"):
        bits.append(f"<b>{msg['latency']:.1f}s</b>")
    n = msg.get("n_sources")
    if n:
        n_docs = len(ui.group_sources(msg.get("sources") or []))
        if n_docs:
            bits.append(f"<b>{n}</b> passages from <b>{n_docs}</b> documents")
        else:
            bits.append(f"<b>{n}</b> passages searched")
    if msg.get("model"):
        bits.append(html.escape(str(msg["model"])))
    if bits:
        st.markdown(
            f'<div class="cb-meta">{"".join(f"<span>{b}</span>" for b in bits)}</div>',
            unsafe_allow_html=True,
        )


def render_feedback(msg: dict) -> None:
    if msg.get("kind") != "answer" or not msg.get("id"):
        return
    given = msg.get("feedback")
    if given:
        text = "Marked helpful. Thanks." if given == "up" else "Marked not helpful. Thanks."
        st.markdown(f'<div class="cb-fb-done">{text}</div>', unsafe_allow_html=True)
        return
    c1, c2, _ = st.columns([0.16, 0.2, 0.64])
    c1.button(
        "Helpful",
        key=f"fb_up_{msg['id']}",
        on_click=set_feedback,
        args=(msg["id"], "up"),
        use_container_width=True,
    )
    c2.button(
        "Not helpful",
        key=f"fb_down_{msg['id']}",
        on_click=set_feedback,
        args=(msg["id"], "down"),
        use_container_width=True,
    )


def render_follow_ups(msg: dict) -> None:
    asked = [m["content"] for m in st.session_state.messages if m.get("role") == "user"]
    picks = ui.follow_ups(msg.get("question", ""), asked, n=3)
    if not picks:
        return
    st.markdown('<div class="cb-fu-head">Ask next</div>', unsafe_allow_html=True)
    cols = st.columns(len(picks))
    for j, q in enumerate(picks):
        cols[j].button(
            q,
            key=f"fu_{msg.get('id', 0)}_{j}",
            on_click=ask,
            args=(q,),
            use_container_width=True,
        )


def render_user(msg: dict) -> None:
    st.markdown(msg["content"])
    if msg.get("redacted"):
        kinds = ", ".join(msg["redacted"])
        st.markdown(
            f'<div class="cb-redacted">Removed before searching: {html.escape(kinds)}. '
            "CollegeBot does not need personal details to answer.</div>",
            unsafe_allow_html=True,
        )


def render_assistant(msg: dict, latest: bool = False) -> None:
    """Render one stored assistant turn: notice / answer, sources, meta, actions."""
    if msg.get("kind") == "error":
        st.markdown(
            '<div class="cb-notice cb-notice-error"><span class="cb-notice-icon">◆</span><div>'
            f'<span class="cb-notice-label">{html.escape(msg.get("label", "Error"))}</span>'
            f"{html.escape(msg['content'])}</div></div>",
            unsafe_allow_html=True,
        )
        return

    if msg.get("kind") in ("blocked", "support"):
        style = "cb-notice-support" if msg["kind"] == "support" else "cb-notice-safety"
        icon = "◎" if msg["kind"] == "support" else "◇"
        st.markdown(
            f'<div class="cb-notice {style}"><span class="cb-notice-icon">{icon}</span><div>'
            f'<span class="cb-notice-label">{html.escape(msg.get("label", "Safety filter"))}</span>'
            f"{html.escape(msg['content'])}</div></div>",
            unsafe_allow_html=True,
        )
        return

    if msg.get("kind") == "refusal":
        st.markdown(
            '<div class="cb-notice cb-notice-refusal"><span class="cb-notice-icon">◇</span><div>'
            '<span class="cb-notice-label">Not in the knowledge base</span>'
            f"{html.escape(msg['content'])}</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(msg["content"])
        if msg.get("fallback_note"):
            st.markdown(
                f'<div class="cb-redacted">{html.escape(msg["fallback_note"])}</div>',
                unsafe_allow_html=True,
            )
        if msg.get("safety_note"):
            st.markdown(
                f'<div class="cb-redacted">{html.escape(msg["safety_note"])}</div>',
                unsafe_allow_html=True,
            )

    if show_sources and msg.get("sources"):
        render_sources(msg["sources"])
    if show_metrics and msg.get("scores"):
        render_metrics(msg["scores"])
    render_meta(msg)
    render_feedback(msg)
    if latest and healthy:
        render_follow_ups(msg)


def error_record(exc: Exception) -> dict:
    """Turn a provider failure into a message a visitor can act on."""
    if isinstance(exc, rag.RateLimited) and rag.is_daily_limit(exc):
        wait = rag.retry_after_seconds(exc)
        when = f"about {max(1, round(wait / 60))} minutes" if wait else "a few hours"
        return {
            "label": "Daily free limit reached",
            "content": (
                "The free Groq tier caps how much this app can answer each day, and "
                f"today's allowance is used up. It refills gradually: try again in {when}."
            ),
        }
    if isinstance(exc, rag.RateLimited):
        # A per-minute cap: it clears on its own within a minute.
        wait = rag.retry_after_seconds(exc)
        when = f"about {wait:.0f} seconds" if wait else "under a minute"
        return {
            "label": "Too many questions per minute",
            "content": (
                "The free Groq tier caps how many tokens this deployment can use "
                f"per minute, and recent questions used them up. Try again in {when} "
                "— nothing is broken."
            ),
        }
    if rag.is_auth_error(exc):
        return {
            "label": "API key rejected",
            "content": (
                "Groq did not accept the configured GROQ_API_KEY: it is invalid or "
                "has been revoked. Create a new free key at console.groq.com/keys and "
                "update .env (locally) or the app's Secrets (Streamlit Cloud)."
            ),
        }
    if isinstance(exc, OSError) and not isinstance(exc, ConnectionError):
        return {"label": "Not configured", "content": str(exc)}
    rag.log.exception("generation failed")
    return {
        "label": "Something went wrong",
        "content": f"{type(exc).__name__}: {exc}",
    }


def render_disclaimer() -> None:
    st.markdown(
        '<div class="cb-disclaimer">Unofficial project, not affiliated with Thapar Institute. '
        "Answers are generated from indexed documents and may be incomplete or out of date "
        "&mdash; verify fees, dates and deadlines with the relevant office.</div>",
        unsafe_allow_html=True,
    )


def render_map_view() -> None:
    import pandas as pd
    import plotly.graph_objects as go

    data = get_places(PLACES_PATH, _mtime(PLACES_PATH))
    view = st.radio(
        "Map", tuple(ui.MAP_VIEWS), horizontal=True, key="map_view", label_visibility="collapsed"
    )
    spec = ui.MAP_VIEWS[view]
    rows = ui.map_rows(data, view)
    if not rows:
        st.info("No map data found in assets/map_places.json.")
        return
    lat, lon = ui.map_center(rows, data, view)
    df = pd.DataFrame(rows)
    df["note"] = df["note"].fillna("").replace("", "-")

    # Plotly's mapbox traces accept a full style, so the basemap can be
    # OpenStreetMap's key-free tiles (ui.MAP_STYLE); Streamlit 1.35's pydeck
    # element only supports Mapbox basemaps, which need a token.  One trace per legend
    # group, in slot order, so a group keeps its colour and the legend can
    # toggle it.
    fig = go.Figure()
    for group, color in zip(spec["groups"], ui.MAP_COLORS):
        sub = df[df["group"] == group]
        if sub.empty:
            continue
        # A ring in the basemap colour keeps overlapping pins apart.
        fig.add_trace(
            go.Scattermapbox(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                marker={"size": 15, "color": "#0e0e0e"},
                hoverinfo="skip",
                showlegend=False,
                legendgroup=group,
            )
        )
        fig.add_trace(
            go.Scattermapbox(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers+text" if spec["labels"] else "markers",
                marker={"size": 11, "color": "rgb({},{},{})".format(*color)},
                text=sub["name"],
                textposition="top center",
                textfont={"color": "#f0efec", "size": 12},
                customdata=sub[["group", "km_from_campus", "note"]].values,
                hovertemplate=(
                    "<b>%{text}</b><br>%{customdata[0]} · %{customdata[1]} km from campus"
                    "<br>%{customdata[2]}<extra></extra>"
                ),
                name=f"{group} ({len(sub)})",
                legendgroup=group,
            )
        )
    fig.update_layout(
        mapbox={
            "style": ui.MAP_STYLE,
            "center": {"lat": lat, "lon": lon},
            "zoom": spec["zoom"],
        },
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=540,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "IBM Plex Sans, sans-serif", "color": "#f5f5f7"},
        legend={
            "orientation": "h",
            "x": 0.01,
            "y": 0.01,
            "xanchor": "left",
            "yanchor": "bottom",
            "bgcolor": "rgba(14,14,18,0.86)",
            "bordercolor": "rgba(255,255,255,0.10)",
            "borderwidth": 1,
            "font": {"size": 12},
        },
        hoverlabel={
            "bgcolor": "#15151b",
            "bordercolor": "rgba(255,255,255,0.18)",
            "font": {"color": "#f5f5f7", "size": 12},
        },
        # The map's own toolbar in the app's colours: a dark panel, muted
        # icons that turn blue on hover.
        modebar={
            "orientation": "v",
            "bgcolor": "rgba(14,14,18,0.88)",
            "color": "#A8A8B3",
            "activecolor": "#3987E5",
        },
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            # Always visible, so zooming is discoverable; only the three
            # controls a map needs (drag already pans).
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "pan2d", "toImage"],
        },
    )
    st.markdown(
        '<div class="cb-map-credit">Hover a pin for details; click a legend entry to hide '
        f"that group. {html.escape(data.get('attribution', ''))} Map tiles (c) OpenStreetMap contributors. "
        "Distances are straight-line.</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="cb-fu-head">Ask CollegeBot</div>', unsafe_allow_html=True)
    cols = st.columns(len(ui.MAP_QUESTIONS[view]))
    for j, q in enumerate(ui.MAP_QUESTIONS[view]):
        cols[j].button(q, key=f"mapq_{view}_{j}", on_click=ask, args=(q,), use_container_width=True)

    with st.expander(f"All {len(df)} places in this view"):
        st.dataframe(
            df[["name", "group", "km_from_campus", "note", "ref"]],
            hide_index=True,
            use_container_width=True,
            column_config={
                "name": "Place",
                "group": "Group",
                "km_from_campus": st.column_config.NumberColumn("From campus", format="%.1f km"),
                "note": "About",
                "ref": st.column_config.LinkColumn("Source"),
            },
        )


if on_map:
    render_map_view()
    render_disclaimer()
    st.stop()


# ------------------------------------------------------------------
# Knowledge base (the chat view only: the map does not need the index)
# ------------------------------------------------------------------
store, store_error = None, None
try:
    with st.spinner(
        "Loading the knowledge base. The first visit after a quiet spell takes "
        "about half a minute while the search index warms up."
    ):
        store = get_store(FAISS_PATH, _mtime(MANIFEST_PATH))
except Exception as exc:  # noqa: BLE001 - surfaced to the user below
    store_error = str(exc)

healthy = store is not None and bool(models)

if healthy:
    status_slot.markdown(
        '<span class="cb-pill cb-pill-ok"><span class="cb-dot"></span>Online</span>',
        unsafe_allow_html=True,
    )
else:
    status_slot.markdown(
        '<span class="cb-pill cb-pill-down"><span class="cb-dot"></span>Unavailable</span>',
        unsafe_allow_html=True,
    )

if store_error:
    st.markdown(
        '<div class="cb-notice cb-notice-error"><span class="cb-notice-icon">◆</span><div>'
        '<span class="cb-notice-label">Knowledge base unavailable</span>'
        f"{html.escape(store_error)}</div></div>",
        unsafe_allow_html=True,
    )
elif not models:
    st.markdown(
        '<div class="cb-notice cb-notice-refusal"><span class="cb-notice-icon">◇</span><div>'
        '<span class="cb-notice-label">Setup needed</span>'
        "No language model is configured, so questions are switched off. Add a free "
        "GROQ_API_KEY (console.groq.com/keys) to .env, or to this app's Secrets on "
        "Streamlit Cloud, then reload.</div></div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Input (pinned to the bottom of the page wherever it is called)
# ------------------------------------------------------------------
typed = st.chat_input("Ask about admissions, fees, hostels...", disabled=not healthy)
question = typed or st.session_state.pending
st.session_state.pending = None


# ------------------------------------------------------------------
# Empty state
# ------------------------------------------------------------------
if not st.session_state.messages and not question:
    stats = []
    if kb["n_files"]:
        stats.append((f"{kb['n_files']}", "Source documents"))
    if kb["n_chunks"]:
        stats.append((f"{kb['n_chunks']:,}", "Indexed passages"))
    if kb["built"]:
        stats.append((kb["built"], "Index built"))
    stat_html = "".join(
        f'<div class="cb-stat"><b>{html.escape(v)}</b><span>{html.escape(lbl)}</span></div>'
        for v, lbl in stats
    )
    n_docs = kb["n_files"] or "its"
    st.markdown(
        '<div class="cb-hero">'
        '<div class="cb-eyebrow">Thapar Institute of Engineering &amp; Technology, Patiala</div>'
        '<div class="cb-hero-title">Ask about Thapar Institute</div>'
        '<div class="cb-hero-sub">Admissions, fees, hostels, food, safety and places around '
        f"Patiala, answered from {n_docs} source documents with the sources shown. When the "
        "documents do not cover a question, CollegeBot says so instead of guessing.</div>"
        f'<div class="cb-stats">{stat_html}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    def topic_card(topic) -> None:
        with st.container(border=True):
            st.markdown(
                f'<div class="cb-topic-title">{html.escape(topic.title)}</div>'
                f'<div class="cb-topic-blurb">{html.escape(topic.blurb)}</div>',
                unsafe_allow_html=True,
            )
            for j, q in enumerate(topic.questions[:2]):
                st.button(
                    q,
                    key=f"topic_{topic.key}_{j}",
                    on_click=ask,
                    args=(q,),
                    use_container_width=True,
                )

    def card_grid(topics) -> None:
        for row in range(0, len(topics), 3):
            cols = st.columns(3)
            for col, topic in zip(cols, topics[row : row + 3]):
                with col:
                    topic_card(topic)

    if healthy:
        st.markdown('<div class="cb-audience-head">Who is asking?</div>', unsafe_allow_html=True)
        audience = st.radio(
            "Who is asking?",
            tuple(ui.AUDIENCES),
            horizontal=True,
            key="audience",
            label_visibility="collapsed",
        )
        lead, rest = ui.topics_for(audience)
        card_grid(lead)
        if rest:
            with st.expander(f"More topics: {', '.join(t.title for t in rest)}"):
                card_grid(rest)
        st.markdown(
            '<div class="cb-more-hint">Pick a question to start, or type your own below.</div>',
            unsafe_allow_html=True,
        )

# ------------------------------------------------------------------
# History
# ------------------------------------------------------------------
messages = st.session_state.messages
for i, msg in enumerate(messages):
    if msg["role"] == "user":
        with st.chat_message("user"):
            render_user(msg)
    else:
        with st.chat_message("assistant"):
            render_assistant(msg, latest=(i == len(messages) - 1 and not question))


# ------------------------------------------------------------------
# Generation
# ------------------------------------------------------------------
if question and healthy:
    # Only answered turns are fed back to the model: errors, safety blocks and
    # the questions that caused them stay out of the next prompt.
    history = ui.history_for_model(messages)
    # Personal data is removed before the question is stored, searched, sent
    # to the model or exported.
    shown, redacted = safety.redact_personal_data(question.strip())
    user_msg = {"role": "user", "content": shown, "redacted": list(redacted)}
    messages.append(user_msg)

    with st.chat_message("user"):
        render_user(user_msg)

    with st.chat_message("assistant"):
        record = {"role": "assistant", "model": model_label, "question": shown, "id": new_id()}
        t0 = time.time()
        try:
            # Layers 1 and 2: rules, then the Prompt Guard model.
            with st.spinner("Reading your question..."):
                verdict = safety.screen_question(question, use_model=True)

            if not verdict.allowed:
                record.update(
                    kind="support" if verdict.action == "support" else "blocked",
                    label=verdict.label,
                    content=verdict.message,
                )
                messages.append(record)
                render_assistant(record)
            else:
                with st.spinner(f"Searching {store.ntotal:,} passages..."):
                    docs = rag.retrieve(store, rag.build_retrieval_query(verdict.text, history))
                    # Layer 3: drop passages that try to give instructions.
                    docs = safety.filter_passages(docs)
                    prompt = rag.build_prompt(verdict.text, docs, history)

                # The primary model first; a labelled fallback only when its
                # free-tier limit is spent (limits are per model).
                chain = [model_choice] + fallback_choices(model_choice)
                streamed, used = None, model_choice
                for n, choice in enumerate(chain):
                    try:
                        llm = get_llm(choice, temperature)
                        streamed = st.write_stream(rag.stream_answer(llm, prompt))
                        used = choice
                        break
                    except rag.RateLimited:
                        if n + 1 == len(chain):
                            raise
                        rag.log.warning(
                            "rate limited on %s, falling back to %s", choice, chain[n + 1]
                        )
                if used != model_choice:
                    record["model"] = LABELS.get(used, used)
                    record["fallback_note"] = (
                        f"Answered by {LABELS.get(used, used)}: the free limit for "
                        f"{model_label} is used up for now."
                    )
                # Layer 4: prompt leaks and contact details not in the sources.
                checked = safety.screen_answer((streamed or "").strip(), docs)
                answer = checked.text
                latency = time.time() - t0

                if is_refusal(answer) or not answer:
                    record.update(
                        kind="refusal",
                        content=answer or REFUSAL_TEXT,
                        sources=[],
                        n_sources=len(docs),
                        latency=latency,
                    )
                    # The streamed text is already painted as a plain answer.
                    # Store the record first, then rerun so history repaints it
                    # with the refusal treatment -- an honest "I don't know"
                    # must not look like an answer.  Appending BEFORE the rerun
                    # matters: st.rerun() raises immediately.
                    messages.append(record)
                    st.rerun()

                cards = rag.source_cards(docs)
                scores = {}
                if show_metrics:
                    from evaluation.quick_score import quick_evaluate

                    scores = quick_evaluate(verdict.text, answer, docs)

                record.update(
                    kind="answer",
                    content=answer,
                    sources=cards,
                    n_sources=len(docs),
                    scores=scores,
                    latency=latency,
                )
                if checked.changed:
                    record["safety_note"] = (
                        "The safety filter removed contact details or links that do not "
                        "appear in the sources."
                    )
                # Appended before the action buttons render, so their callbacks
                # can find this turn on the next run.
                messages.append(record)
                if checked.changed:
                    # The stream already showed what was removed: repaint.
                    st.rerun()
                if record.get("fallback_note"):
                    st.markdown(
                        f'<div class="cb-redacted">{html.escape(record["fallback_note"])}</div>',
                        unsafe_allow_html=True,
                    )
                if show_sources:
                    render_sources(cards)
                if show_metrics:
                    render_metrics(scores)
                render_meta(record)
                render_feedback(record)
                render_follow_ups(record)

        except Exception as exc:  # noqa: BLE001 - every failure gets a readable notice
            if any(m is record for m in messages):
                # Answered, but drawing the extras failed: keep the answer.
                rag.log.exception("rendering the answer extras failed")
            else:
                record.update(kind="error", **error_record(exc))
                messages.append(record)
                render_assistant(record)

# ------------------------------------------------------------------
# Export (last, so it includes the turn answered in this run)
# ------------------------------------------------------------------
if st.session_state.messages:
    export_slot.download_button(
        "Download this chat",
        data=ui.conversation_markdown(st.session_state.messages),
        file_name="collegebot-conversation.md",
        mime="text/markdown",
        use_container_width=True,
    )

render_disclaimer()
