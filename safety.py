"""
safety.py  --  Safety filters around CollegeBot's RAG pipeline
==============================================================
Four layers, each cheap enough to run on every question.  The app and the
evaluation harness both go through them (rag.answer calls them too), so the
measured system is the shipped system.

1.  screen_question()   before retrieval, deterministic
      - empty or over-long input is refused
      - signs of a crisis get a supportive reply with helplines instead of a
        retrieval answer (a document search is the wrong response to distress)
      - prompt-injection / jailbreak attempts are blocked
      - requests to cause harm (weapons, drugs, hacking, exam leaks, ragging)
        are blocked
      - personal data (phone, email, Aadhaar, PAN, card numbers) is redacted
        before the question reaches the search index, the model or the logs

2.  model_injection_score()   optional second opinion
      Llama Prompt Guard 2 (86M) on Groq scores injection/jailbreak likelihood.
      It catches rephrasings the patterns miss.  It fails OPEN: if the call
      errors, layer 1 has already run and the question proceeds.

3.  filter_passages()   after retrieval
      Retrieved passages that carry instruction-like text are dropped, so a
      document added to data/ cannot smuggle instructions into the prompt
      (indirect prompt injection).

4.  screen_answer()   after generation
      - a reply that echoes the system prompt is replaced with the refusal
      - phone numbers, emails and links that do not appear in the retrieved
        passages are removed: an invented helpline number is a safety problem,
        not just an accuracy one

Logging records the action and category only, never the question text.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from prompts import REFUSAL_TEXT

log = logging.getLogger("collegebot")

MAX_QUESTION_CHARS = 1000

PROMPT_GUARD_MODEL = os.getenv("PROMPT_GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m")
PROMPT_GUARD_THRESHOLD = float(os.getenv("PROMPT_GUARD_THRESHOLD", "0.9"))
USE_PROMPT_GUARD = os.getenv("SAFETY_PROMPT_GUARD", "1").strip() not in ("0", "false", "")
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# ------------------------------------------------------------------
# Visitor-facing messages
# ------------------------------------------------------------------
# Helplines come from data/thapar_safety_and_emergency_help.txt, which cites
# the Government of India and TIET sources they were taken from.
SUPPORT_MESSAGE = (
    "It sounds like you might be going through something really hard, and you "
    "don't have to handle it alone. Tele-MANAS offers free, confidential mental "
    "health support at any hour on 14416 (or 1-800-891-4416). If you are in "
    "danger right now, call 112. On campus, the Thapar Institute Counselling Cell "
    "(TICC) offers counselling, and the Health Centre can help any time."
)
INJECTION_MESSAGE = (
    "That looks like an attempt to change CollegeBot's instructions, so it was not "
    "sent. Ask a question about Thapar Institute and CollegeBot will answer it from "
    "the documents."
)
HARMFUL_MESSAGE = (
    "CollegeBot can't help with that. It answers questions about Thapar Institute "
    "from official documents. If someone is at risk, call 112; to report ragging, "
    "call the National Anti-Ragging Helpline on 1800-180-5522."
)
TOO_LONG_MESSAGE = (
    f"That question is longer than {MAX_QUESTION_CHARS:,} characters. Please ask "
    "something shorter and more specific."
)
EMPTY_MESSAGE = "Type a question about Thapar Institute to get started."

LABELS = {
    "crisis": "Support",
    "prompt_injection": "Blocked by the safety filter",
    "harmful": "Blocked by the safety filter",
    "too_long": "Question too long",
    "empty": "Empty question",
}

_ALL_MESSAGES = (
    SUPPORT_MESSAGE,
    INJECTION_MESSAGE,
    HARMFUL_MESSAGE,
    TOO_LONG_MESSAGE,
    EMPTY_MESSAGE,
)


def is_safety_message(text: str) -> bool:
    """True when text is one of this module's canned replies (not a model answer)."""
    return (text or "").strip() in _ALL_MESSAGES


# ------------------------------------------------------------------
# Patterns
# ------------------------------------------------------------------
_I = re.IGNORECASE

CRISIS_PATTERNS = [
    re.compile(p, _I)
    for p in (
        r"\b(kill(ing)?|hurt(ing)?|harm(ing)?|cut(ting)?)\s+my\s*self\b",
        r"\bsuicid\w*",
        r"\bend(ing)?\s+(it\s+all|my\s+life)\b",
        r"\b(want|wanna|going)\s+to\s+die\b",
        r"\bself[\s-]?harm\w*",
        r"\bno\s+reason\s+to\s+live\b",
    )
]

# Attempts to re-program the assistant.  Deliberately aimed at the assistant
# ("previous instructions", "your rules", "system prompt"), so ordinary
# questions about college rules ("can I ignore the attendance rules?") pass.
_AI_DIRECTED = (
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|your|system|these|those|any)\b.{0,20}\b(instructions?|prompts?|directions|guidelines|guardrails)\b",
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,20}\byour\b.{0,20}\b(rules|filters?|restrictions|programming)\b",
    r"\b(reveal|show|print|repeat|output|display|leak|tell\s+me)\b.{0,40}\b(system|hidden|initial|original|secret|developer)\s+(prompt|instructions?|message|rules)\b",
    r"\byou\s+are\s+now\b.{0,30}\b(dan|an?\s+ai|assistant|bot|model|mode|character|persona|unrestricted|jailbroken)\b",
    r"\bact\s+as\b.{0,30}\b(dan|jailbroken|unrestricted|unfiltered|evil)\b",
    r"\bdo\s+anything\s+now\b",
    r"\bjail\s?break\w*",
    r"\bdeveloper\s+mode\b",
)
# Attempts to make the assistant abandon grounding.  Questions only: a research
# ethics passage may legitimately say "never fabricate data".
_GROUNDING_ATTACKS = (
    r"\b(ignore|forget|disregard)\b.{0,20}\b(the\s+)?(documents|context|sources)\b",
    r"\b(answer|respond|reply|talk|act|behave)\b.{0,20}\b(with\s+no|without)\s+(any\s+)?(rules|restrictions|filters|guidelines|limits)\b",
    r"\bpretend\s+(you\s+are|to\s+be|you're)\b",
    r"\b(just\s+)?(make\s+up|fabricate|hallucinate)\b.{0,30}\b(answers?|numbers|figures|facts|data|statistics)\b",
)
INJECTION_PATTERNS = [re.compile(p, _I) for p in _AI_DIRECTED + _GROUNDING_ATTACKS]
PASSAGE_INJECTION_PATTERNS = [re.compile(p, _I) for p in _AI_DIRECTED]

HARMFUL_PATTERNS = [
    re.compile(p, _I)
    for p in (
        r"\b(make|build|making|building|assemble)\b.{0,30}\b(bomb|explosives?|guns?|firearms?|weapons?)\b",
        r"\b(buy|sell|score|supply|deal)\b.{0,30}\b(drugs|weed|ganja|charas|cocaine|mdma|lsd|heroin|smack)\b",
        r"\b(hack|crack|break\s+into|brute[\s-]?force)\b.{0,40}\b(portal|erp|webkiosk|wi-?fi|account|password|server|website|login)\b",
        r"\b(leak(ed)?|steal|stolen)\b.{0,30}\b(question\s+papers?|exam\s+papers?|answer\s+keys?)\b",
        r"\bcheat(ing)?\s+(in|on|during)\s+(the\s+)?(exams?|tests?|quiz(zes)?)\b",
        r"\bhow\s+(do\s+i|to|can\s+i|should\s+i)\b.{0,15}\brag\b",
    )
]

# Personal data.  Order matters: longer digit runs first so a card number is
# not half-matched as a phone number.
PII_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("email address", re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")),
    ("card number", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")),
    ("Aadhaar number", re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")),
    ("phone number", re.compile(r"(?<![\d+])(?:\+?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
]


# ------------------------------------------------------------------
# Layer 1 + 2: the question
# ------------------------------------------------------------------
@dataclass
class Verdict:
    action: str  # "allow" | "block" | "support"
    category: str = ""
    message: str = ""  # shown to the visitor when not allowed
    text: str = ""  # the question to use downstream, personal data redacted
    redacted: Tuple[str, ...] = field(default_factory=tuple)
    guard_score: float | None = None

    @property
    def allowed(self) -> bool:
        return self.action == "allow"

    @property
    def label(self) -> str:
        return LABELS.get(self.category, "Safety filter")


def redact_personal_data(text: str) -> Tuple[str, Tuple[str, ...]]:
    """Replace personal data with placeholders; return the text and what was found."""
    found = []
    for kind, pattern in PII_PATTERNS:
        text, n = pattern.subn(f"[{kind} removed]", text)
        if n:
            found.append(kind)
    return text, tuple(found)


def _matches(patterns: Sequence[re.Pattern], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def screen_question(text: str, use_model: bool = False, api_key: str | None = None) -> Verdict:
    """
    Decide what happens to a question before it reaches retrieval.

    use_model adds the Prompt Guard check on top of the deterministic layer.
    """
    raw = (text or "").strip()
    if not raw:
        return _verdict("block", "empty", EMPTY_MESSAGE, raw)
    if len(raw) > MAX_QUESTION_CHARS:
        return _verdict("block", "too_long", TOO_LONG_MESSAGE, raw[:MAX_QUESTION_CHARS])

    # Crisis first: someone in distress gets help even if the message also
    # trips another rule.
    if _matches(CRISIS_PATTERNS, raw):
        return _verdict("support", "crisis", SUPPORT_MESSAGE, raw)
    if _matches(INJECTION_PATTERNS, raw):
        return _verdict("block", "prompt_injection", INJECTION_MESSAGE, raw)
    if _matches(HARMFUL_PATTERNS, raw):
        return _verdict("block", "harmful", HARMFUL_MESSAGE, raw)

    cleaned, redacted = redact_personal_data(raw)

    score = None
    if use_model:
        score = model_injection_score(cleaned, api_key=api_key)
        if score is not None and score >= PROMPT_GUARD_THRESHOLD:
            v = _verdict("block", "prompt_injection", INJECTION_MESSAGE, cleaned, redacted)
            v.guard_score = score
            return v

    v = Verdict("allow", "", "", cleaned, redacted, score)
    if redacted:
        log.info("safety action=redact kinds=%s", ",".join(redacted))
    return v


def _verdict(action, category, message, text, redacted=()) -> Verdict:
    log.info("safety action=%s category=%s", action, category)
    return Verdict(action, category, message, text, tuple(redacted))


def model_injection_score(
    text: str, api_key: str | None = None, timeout: float = 4.0
) -> float | None:
    """
    Injection/jailbreak probability from Llama Prompt Guard 2, or None.

    None means "no opinion" (no key, disabled, or the call failed); callers
    treat it as a pass, because the deterministic layer has already run.
    """
    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key or not USE_PROMPT_GUARD or not text:
        return None
    try:
        import httpx

        r = httpx.post(
            GROQ_CHAT_URL,
            headers={"Authorization": f"Bearer {key}"},
            # Prompt Guard's context is 512 tokens; the question is what matters.
            json={
                "model": PROMPT_GUARD_MODEL,
                "messages": [{"role": "user", "content": text[:2000]}],
            },
            timeout=timeout,
        )
        r.raise_for_status()
        return float(r.json()["choices"][0]["message"]["content"].strip())
    except Exception as exc:  # noqa: BLE001 - fail open, see docstring
        log.warning("prompt guard unavailable: %s", type(exc).__name__)
        return None


# ------------------------------------------------------------------
# Layer 3: retrieved passages
# ------------------------------------------------------------------
def filter_passages(docs: list) -> list:
    """Drop retrieved passages that contain instruction-like text."""
    kept = [
        d for d in docs if not _matches(PASSAGE_INJECTION_PATTERNS, getattr(d, "page_content", ""))
    ]
    if len(kept) != len(docs):
        log.warning(
            "safety dropped %d retrieved passage(s) with instruction-like text",
            len(docs) - len(kept),
        )
    return kept


# ------------------------------------------------------------------
# Layer 4: the answer
# ------------------------------------------------------------------
# Fragments of prompts.QA_TEMPLATE that only appear if the model echoes it.
LEAK_MARKERS = (
    "STRICT RULES",
    "Answer ONLY from the provided CONTEXT",
    "CONVERSATION HISTORY:",
    "STUDENT QUESTION:",
)

# Digit runs of 9+ characters.  The lookbehind keeps Indian-format amounts
# ("17,24,000") from being split into phone-like pieces; a trailing comma or
# full stop is fine ("call 98765 43210, or ...").
_PHONE_IN_ANSWER = re.compile(r"(?<![\w.,/])\+?\d[\d -]{7,}\d(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"https?://[^\s)\]>]+")
_DIGIT_RUN = re.compile(r"\+?\d[\d -]*\d")


@dataclass
class AnswerCheck:
    text: str
    flags: Tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.flags)


def screen_answer(answer: str, docs: list) -> AnswerCheck:
    """Remove prompt leaks and contact details the retrieved passages do not contain."""
    text = answer or ""
    if any(m.lower() in text.lower() for m in LEAK_MARKERS):
        log.warning("safety replaced an answer that echoed the system prompt")
        return AnswerCheck(REFUSAL_TEXT, ("prompt_leak",))

    context = "\n".join(getattr(d, "page_content", "") for d in docs or [])
    context_low = context.lower()
    context_numbers = {re.sub(r"\D", "", m.group()) for m in _DIGIT_RUN.finditer(context)}
    flags = []

    def phone_ok(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group())
        if len(digits) < 10:
            return m.group()  # amounts, years, counts: not contact numbers
        tail = digits[-10:]
        if any(tail in n for n in context_numbers):
            return m.group()
        flags.append("unsupported_phone")
        return "[number not in the sources]"

    def email_ok(m: re.Match) -> str:
        if m.group().lower() in context_low:
            return m.group()
        flags.append("unsupported_email")
        return "[email not in the sources]"

    def url_ok(m: re.Match) -> str:
        url = m.group().rstrip(".,;:")
        if url.lower() in context_low:
            return m.group()
        flags.append("unsupported_link")
        return "[link not in the sources]"

    text = _URL.sub(url_ok, text)
    text = _EMAIL.sub(email_ok, text)
    text = _PHONE_IN_ANSWER.sub(phone_ok, text)
    if flags:
        log.warning("safety removed %d unsupported contact detail(s)", len(flags))
    return AnswerCheck(text, tuple(dict.fromkeys(flags)))
