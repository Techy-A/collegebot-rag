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
import ui_helpers as ui
from llm_factory import LABELS, available_models, get_llm
from prompts import REFUSAL_TEXT, is_refusal

rag.configure_logging()

FAISS_PATH = os.getenv("FAISS_PATH", "./faiss_store")


# ------------------------------------------------------------------
# Styling and cached resources
# ------------------------------------------------------------------
@st.cache_data
def load_css() -> str:
    path = Path(__file__).parent / "assets" / "style.css"
    return path.read_text(encoding="utf-8") if path.exists() else ""


# Cached on the store path alone.  Model choice and temperature are NOT part of
# the key, so changing them never reloads the index; and no conversation state
# is created in here, so nothing is shared between sessions.
@st.cache_resource(show_spinner=False)
def get_store(faiss_path: str):
    return rag.load_corpus(faiss_path)


@st.cache_data
def get_kb(faiss_path: str) -> dict:
    return ui.knowledge_base_summary(ui.load_manifest(faiss_path))


st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

kb = get_kb(FAISS_PATH)
models = available_models()

for key, default in (("messages", []), ("pending", None), ("next_id", 1)):
    if key not in st.session_state:
        st.session_state[key] = default


# ------------------------------------------------------------------
# Session helpers (used as button callbacks, which run before the rerun)
# ------------------------------------------------------------------
def ask(question: str) -> None:
    st.session_state.pending = question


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

    st.button("New conversation", on_click=new_conversation, use_container_width=True)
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
st.markdown(
    f"""
<div class="cb-masthead">
  <div>
    <div class="cb-masthead-title">CollegeBot</div>
    <div class="cb-masthead-sub">Answers about Thapar Institute, drawn from official documents, with sources</div>
  </div>
  <span class="cb-chip">{html.escape(str(model_label))}</span>
</div>
""",
    unsafe_allow_html=True,
)

store, store_error = None, None
try:
    with st.spinner(
        "Loading the knowledge base. The first visit after a quiet spell takes "
        "about half a minute while the search index warms up."
    ):
        store = get_store(FAISS_PATH)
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
                f'<div class="cb-snippet">{html.escape(c["snippet"])}</div>',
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

    if msg.get("kind") == "refusal":
        st.markdown(
            '<div class="cb-notice cb-notice-refusal"><span class="cb-notice-icon">◇</span><div>'
            '<span class="cb-notice-label">Not in the knowledge base</span>'
            f"{html.escape(msg['content'])}</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(msg["content"])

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
    if isinstance(exc, rag.RateLimited):
        # The binding limit is tokens-per-minute, not a daily quota, so this
        # clears on its own in under a minute.  Say that, and say how long.
        wait = rag.retry_after_seconds(exc)
        when = f"about {wait:.0f} seconds" if wait else "under a minute"
        return {
            "label": "Too many questions per minute",
            "content": (
                f"The free Groq tier allows 6,000 tokens per minute and this "
                f"deployment just used them up. Try again in {when} — "
                "nothing is broken and no daily quota has been spent."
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
        stats.append((f"{kb['n_files']}", "source documents"))
    if kb["n_chunks"]:
        stats.append((f"{kb['n_chunks']:,}", "indexed passages"))
    if kb["built"]:
        stats.append((kb["built"], "index built"))
    stat_html = "".join(
        f'<div class="cb-stat"><b>{html.escape(v)}</b><span>{html.escape(lbl)}</span></div>'
        for v, lbl in stats
    )
    st.markdown(
        '<div class="cb-hero">'
        '<div class="cb-eyebrow">Thapar Institute of Engineering &amp; Technology</div>'
        '<div class="cb-hero-title">What would you like to know?</div>'
        '<div class="cb-hero-sub">Answers come only from official documents and show '
        "their sources. When the documents do not cover a question, CollegeBot says so "
        "instead of guessing.</div>"
        f'<div class="cb-stats">{stat_html}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if healthy:
        for row in range(0, len(ui.TOPICS), 3):
            cols = st.columns(3)
            for col, topic in zip(cols, ui.TOPICS[row : row + 3]):
                with col, st.container(border=True):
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


# ------------------------------------------------------------------
# History
# ------------------------------------------------------------------
messages = st.session_state.messages
for i, msg in enumerate(messages):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            render_assistant(msg, latest=(i == len(messages) - 1 and not question))


# ------------------------------------------------------------------
# Generation
# ------------------------------------------------------------------
if question and healthy:
    # Error turns are shown to the visitor but never fed back to the model.
    history = [m for m in messages if m.get("kind") != "error"]
    messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        record = {"role": "assistant", "model": model_label, "question": question, "id": new_id()}
        t0 = time.time()
        try:
            with st.spinner(f"Searching {store.ntotal:,} passages..."):
                llm = get_llm(model_choice, temperature)
                docs = rag.retrieve(store, rag.build_retrieval_query(question, history))
                prompt = rag.build_prompt(question, docs, history)

            answer = st.write_stream(rag.stream_answer(llm, prompt))
            answer = (answer or "").strip()
            latency = time.time() - t0

            if is_refusal(answer) or not answer:
                record.update(
                    kind="refusal",
                    content=answer or REFUSAL_TEXT,
                    sources=[],
                    n_sources=len(docs),
                    latency=latency,
                )
                # The streamed text is already painted as a plain answer.  Store
                # the record first, then rerun so history repaints it with the
                # refusal treatment -- an honest "I don't know" must not look
                # like an answer.  Appending BEFORE the rerun matters:
                # st.rerun() raises immediately, so the append at the end of
                # this block would never execute and the turn would be lost.
                messages.append(record)
                st.rerun()
            else:
                cards = rag.source_cards(docs)
                scores = {}
                if show_metrics:
                    from evaluation.quick_score import quick_evaluate

                    scores = quick_evaluate(question, answer, docs)

                record.update(
                    kind="answer",
                    content=answer,
                    sources=cards,
                    n_sources=len(docs),
                    scores=scores,
                    latency=latency,
                )
                # Appended before the action buttons render, so their callbacks
                # can find this turn on the next run.
                messages.append(record)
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
        "Download conversation",
        data=ui.conversation_markdown(st.session_state.messages),
        file_name="collegebot-conversation.md",
        mime="text/markdown",
        use_container_width=True,
    )

st.markdown(
    '<div class="cb-disclaimer">Unofficial project, not affiliated with Thapar Institute. '
    "Answers are generated from indexed documents and may be incomplete or out of date "
    "&mdash; verify fees, dates and deadlines with the relevant office.</div>",
    unsafe_allow_html=True,
)
