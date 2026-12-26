"""
LinkedIn Post Generator: a LangChain / LangGraph agent with conditional routing.

    user input (topic + language)
        -> ROUTER agent        : an LLM classifies the topic as Tech or General
        -> conditional handover: Tech -> Tech Writer agent, otherwise -> General Writer agent
        -> VALIDATOR           : 2-4 short paragraphs, ends with a question, right language, plain text
        -> (retry with feedback, at most MAX_ATTEMPTS drafts)  ->  final post

Run:  python linkedin_post_agent.py --topic "AI in Healthcare" --language English
Key:  environment variable GEMINI_API_KEY (or Colab Secrets). The key is never written in the code.
"""
import os, re, getpass
from typing import Callable, Literal, TypedDict

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

# ----------------------------------------------------------------------------- settings
SECRET_NAME = "GEMINI_API_KEY"   # name of the Colab secret / environment variable that holds the API key
LLM_MODEL = None                 # None = pick a working Gemini Flash model automatically, or force one, e.g. "gemini-3.5-flash"

MAX_ATTEMPTS = 3                 # 1 first draft + up to 2 revisions requested by the validator
MIN_PARAGRAPHS, MAX_PARAGRAPHS = 2, 4
MAX_PARAGRAPH_WORDS = 60         # what "short paragraph" means in the validator
MIN_WORDS, MAX_WORDS = 50, 250   # length of the whole post

# language name (as the user types it) -> ISO code used by the automatic language check
LANG_CODES = {"english": "en", "spanish": "es", "bengali": "bn", "bangla": "bn", "french": "fr", "german": "de",
              "hindi": "hi", "portuguese": "pt", "italian": "it", "arabic": "ar", "urdu": "ur", "indonesian": "id", "turkish": "tr"}

def clean_key(value, name: str = "GEMINI_API_KEY") -> str:
    """Trim spaces and quotes around a pasted key, and stop early if it holds characters an API key never has."""
    key = (value or "").strip().strip("\"'\u201c\u201d\u2018\u2019").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise RuntimeError(f"The value of '{name}' is not a valid API key: it is empty or has spaces, quotes or non-English "
                           f"characters. Paste the real key exactly as Google AI Studio shows it.")
    return key


def get_secret(name: str) -> str:
    """Read an API key WITHOUT hard-coding it: Colab Secrets first, then an environment variable, then a hidden prompt."""
    try:
        from google.colab import userdata
        try:
            value = userdata.get(name)
        except Exception as e:                    # secret missing or notebook access switched off
            print(f"[!] Colab secret '{name}' is not available ({type(e).__name__}).\n"
                  f"    Open the key icon in the left sidebar, add '{name}' and switch on 'Notebook access'.")
        else:
            return clean_key(value, name)
    except ImportError:
        pass                                       # not running on Colab
    if os.environ.get(name):
        return clean_key(os.environ[name], name)
    return clean_key(getpass.getpass(f"Enter {name} (hidden; it is not stored anywhere): "), name)


def make_llm(model: str, api_key: str, temperature: float | None = None, max_retries: int = 6):
    """A LangChain chat model for Gemini (retries automatically on rate limits)."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    extra = {} if temperature is None else {"temperature": temperature}
    return ChatGoogleGenerativeAI(model=model, api_key=api_key, max_retries=max_retries, **extra)


def rank_gemini_models(model_ids) -> list[str]:
    """Order Gemini text models best-first: stable Flash (newest first), then Flash-Lite, then previews."""
    skip = ("image", "tts", "audio", "live", "embedding", "native", "computer", "robotics", "thinking", "customtools")
    ranked = []
    for mid in model_ids:
        mid = mid.split("/")[-1]
        if any(s in mid for s in skip):
            continue
        m = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?(-preview[\w.-]*)?", mid)
        if m:
            ranked.append((bool(m.group(3)), bool(m.group(2)), -float(m.group(1)), mid))
    return [r[3] for r in sorted(ranked)]


def pick_model(api_key: str) -> str:
    """Return a Gemini model id that really answers for this key (model names and free-tier access change often)."""
    if LLM_MODEL:
        return LLM_MODEL
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        candidates = rank_gemini_models([m.name for m in client.models.list() if "generateContent" in (m.supported_actions or [])])
    except Exception as e:
        print("Could not list models:", type(e).__name__, "- using a built-in shortlist")
        candidates = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    print("Candidates, best first:", candidates[:6])
    for mid in candidates[:6]:
        try:
            make_llm(mid, api_key, max_retries=1).invoke("Reply with the single word: OK")
            return mid
        except Exception as e:
            if "API key not valid" in str(e) or "API_KEY_INVALID" in str(e):
                raise RuntimeError(f"The API key was rejected. Check the '{SECRET_NAME}' secret.") from None
            print(f"  - {mid}: not usable ({type(e).__name__}), trying the next one")
    raise RuntimeError("No usable Gemini model for this key. Set LLM_MODEL by hand.")

ROUTER_PROMPT = """You are the ROUTER agent of a LinkedIn post generator. Classify the user's topic as exactly one of:

- Tech: the main subject IS a technology or its engineering and use: software, AI / machine learning, data, cloud,
  cybersecurity, programming, hardware, networks and telecom technology, digital products, tech-industry trends.
- General: everything else: careers, leadership, productivity and work habits, health and wellbeing, education, finance,
  marketing, culture, personal growth, even when technology is only a tool or the backdrop.

Decision rule: would the post mainly explain or discuss a technology (how it works, how it is built, what it enables)?
Yes -> Tech. If technology is incidental -> General.
Examples: "AI in Healthcare" -> Tech (AI is the subject). "Remote Work Productivity" -> General (habits, not a technology).
"Time-management tips for developers" -> General (it is about habits).
The topic may be written in any language. Give the reasoning as one short sentence in English."""

TECH_PERSONA = """You are the TECH WRITER agent: a senior engineer and technical leader who writes LinkedIn posts for technology
professionals, hiring managers and curious peers.
Style: precise and credible, plain language, no buzzwords or hype. Offer one concrete insight, example, trade-off or trend.
Explain jargon in a few words, and be honest about limits and risks.
"""

GENERAL_PERSONA = """You are the GENERAL WRITER agent: a career and business communicator who writes LinkedIn posts for a broad
professional audience.
Style: warm, relatable and practical. Open with a human observation or a small story, give one clear takeaway, avoid jargon.
"""

COMMON_RULES = """
Rules for every post
- Write the ENTIRE post in {language}. (Unavoidable technical terms or acronyms such as AI or API may stay in Latin letters.)
- 2 to 4 short paragraphs separated by one blank line; each paragraph has 1-3 sentences and at most 60 words.
- The first sentence is a hook. Tone: professional, engaging, authentic first-person voice.
- End with ONE thoughtful question for the readers as the very last sentence; it must end with a question mark.
- Plain text only: no hashtags, no emojis, no headings, no bullet points, no markdown, no quotation marks around the post.
- Do not invent statistics, quotes, studies or company claims; stay general and verifiable.
- Output only the post text.
"""

class TopicRoute(BaseModel):
    """The router agent's decision."""
    category: Literal["Tech", "General"] = Field(..., description="Tech if the topic is mainly about a technology, otherwise General.")
    reasoning: str = Field(..., description="One short sentence (English) explaining the decision.")


def msg_text(m) -> str:
    """Plain text of a LangChain message (Gemini 3 returns a list of content blocks)."""
    t = getattr(m, "text", None)                 # a str subclass in LangChain 1.x
    if t is not None and not isinstance(t, str):
        t = t() if callable(t) else str(t)
    if t is None:
        c = m.content
        t = c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))
    return t.strip()


def clean_post(text: str) -> str:
    """Remove code fences, wrapping quotes and extra blank lines that models sometimes add."""
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", text).strip()
    if len(text) > 1 and text[0] in "\"\u201c" and text[-1] in "\"\u201d":
        text = text[1:-1].strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def make_classifier(llm) -> Callable[[str], TopicRoute]:
    """ROUTER agent: an LLM call with structured output that returns Tech or General plus a reason."""
    structured = llm.with_structured_output(TopicRoute)

    def classify(topic: str) -> TopicRoute:
        route = structured.invoke([("system", ROUTER_PROMPT), ("human", f"Topic: {topic}")])
        if route is None:      # rare: the model returned nothing parseable -> safe default, and say so
            return TopicRoute(category="General", reasoning="The router returned no answer, so the default writer (General) is used.")
        return route
    return classify


def make_writer(llm, persona: str) -> Callable[..., str]:
    """WRITER agent: same rules for every writer, but a different persona (Tech vs General)."""
    def write(topic: str, language: str, previous: str | None = None, issues: list | None = None) -> str:
        system = persona + COMMON_RULES.format(language=language)
        human = f"Topic: {topic}\nLanguage: {language}"
        if previous and issues:      # revision round: show the draft and the validator's complaints
            human += ("\n\nREVISION NEEDED. This is your previous draft:\n<draft>\n" + previous + "\n</draft>\n"
                      "Rewrite it and fix every problem below, keeping the topic, language and style:\n"
                      + "\n".join(f"- {i}" for i in issues))
        return clean_post(msg_text(llm.invoke([("system", system), ("human", human)])))
    return write

def language_ok(text: str, language: str) -> tuple[bool, str]:
    """Is the post written in the requested language? Script check for Bengali, langdetect for the others."""
    code_ = LANG_CODES.get(language.strip().lower())
    if code_ is None:
        return True, f"no automatic check for '{language}'"
    if code_ == "bn":
        letters = [c for c in text if c.isalpha()]
        share = sum("\u0980" <= c <= "\u09ff" for c in letters) / max(1, len(letters))
        return share >= 0.5, f"{share:.0%} of the letters are Bengali script"
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        got = detect(text)
        return got == code_, f"detected '{got}', expected '{code_}'"
    except Exception as e:
        return True, f"language check skipped ({type(e).__name__})"


def check_post(post: str, language: str) -> list[dict]:
    """Rule-based quality gate. Returns one dict per check: check / ok / detail / fix (the fix text goes back to the writer)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", post.strip()) if p.strip()]
    words = [len(p.split()) for p in paras]
    total = sum(words)
    checks = []

    def add(name, ok, detail, fix):
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "fix": fix})

    add(f"{MIN_PARAGRAPHS}-{MAX_PARAGRAPHS} paragraphs", MIN_PARAGRAPHS <= len(paras) <= MAX_PARAGRAPHS, f"{len(paras)} paragraph(s)",
        f"Use between {MIN_PARAGRAPHS} and {MAX_PARAGRAPHS} paragraphs separated by one blank line (you wrote {len(paras)}).")
    long_ones = [str(i + 1) for i, w in enumerate(words) if w > MAX_PARAGRAPH_WORDS]
    add(f"short paragraphs (max {MAX_PARAGRAPH_WORDS} words)", not long_ones, "words per paragraph: " + (", ".join(map(str, words)) or "none"),
        f"Shorten paragraph(s) {', '.join(long_ones)} to at most {MAX_PARAGRAPH_WORDS} words each.")
    add(f"length ({MIN_WORDS}-{MAX_WORDS} words)", MIN_WORDS <= total <= MAX_WORDS, f"{total} words",
        f"Make the whole post between {MIN_WORDS} and {MAX_WORDS} words (it is {total} now).")
    ends_q = bool(re.search(r"[?\uff1f\u061f]\s*[\"'\u201d\u2019\u00bb)\]]*\s*$", post.strip()))
    add("ends with a question", ends_q, "last sentence is a question" if ends_q else "does not end with a question mark",
        "End the post with one thoughtful question for the readers; the last sentence must end with a question mark.")
    has_tags = bool(re.search(r"#\w+", post))
    add("no hashtags", not has_tags, "none found" if not has_tags else "hashtag found", "Remove all hashtags.")
    has_md = bool(re.search(r"(^|\n)\s*([-*\u2022]|\d+[.)])\s+|\*\*|(^|\n)#{1,6}\s", post))
    add("plain text (no markdown / lists)", not has_md, "none found" if not has_md else "bullet, heading or bold markup found",
        "Use plain paragraphs only: no bullet points, numbered lists, headings or bold markup.")
    has_emoji = bool(re.search("[\U0001F300-\U0001FAFF\u2600-\u27BF]", post))
    add("no emojis", not has_emoji, "none found" if not has_emoji else "emoji found", "Remove all emojis.")
    ok, detail = language_ok(post, language)
    add(f"written in {language}", ok, detail, f"Write the entire post in {language}.")
    return checks

class PostState(TypedDict, total=False):
    topic: str
    language: str
    category: str      # "Tech" | "General"   (set by the router)
    reasoning: str     # why the router chose it
    writer: str        # "tech_writer" | "general_writer"
    post: str          # latest draft
    attempt: int       # number of drafts written so far
    issues: list       # validator complaints about the latest draft (sent to the writer on retry)
    checks: list       # full validator report
    passed: bool
    trace: list        # human-readable log of every step


WRITER_LABEL = {"tech_writer": "Tech Writer", "general_writer": "General Writer"}


def pick_writer(state: dict) -> str:
    """CONDITIONAL HANDOVER: a Tech topic goes to the Tech Writer; anything else goes to the General Writer."""
    return "tech_writer" if state.get("category") == "Tech" else "general_writer"


def _log(state: dict, label: str, text: str) -> list:
    trace = list(state.get("trace", []))
    trace.append(f"[{len(trace) + 1}] {label:<14} {text}")
    return trace


def build_graph(classify: Callable, write_tech: Callable, write_general: Callable):
    """Wire the agents into a LangGraph state machine:  router -> (tech | general writer) -> validator -> (retry | end)."""

    def router(state: PostState) -> dict:
        route = classify(state["topic"])
        update = {"category": route.category, "reasoning": route.reasoning, "attempt": 0, "issues": [], "passed": False}
        update["writer"] = pick_writer(update)
        trace = _log(state, "ROUTER", f"topic classified as {route.category}: {route.reasoning}")
        update["trace"] = _log({"trace": trace}, "HANDOVER", f"category '{route.category}' -> {WRITER_LABEL[update['writer']]}")
        return update

    def writer_node(write: Callable, label: str):
        def node(state: PostState) -> dict:
            attempt = state.get("attempt", 0) + 1
            previous = state.get("post") if state.get("issues") else None
            post = write(state["topic"], state["language"], previous, state.get("issues"))
            n_par = len([p for p in re.split(r"\n\s*\n", post.strip()) if p.strip()])
            note = f"draft {attempt} written in {state['language']} ({len(post.split())} words, {n_par} paragraph(s))"
            if previous:
                note += ", revised after validator feedback"
            return {"post": post, "attempt": attempt, "trace": _log(state, label.upper(), note)}
        return node

    def validator(state: PostState) -> dict:
        checks = check_post(state["post"], state["language"])
        failed = [c for c in checks if not c["ok"]]
        if not failed:
            msg = f"PASS - all {len(checks)} checks met"
        elif state["attempt"] < MAX_ATTEMPTS:
            msg = (f"FAIL ({'; '.join(c['check'] for c in failed)}) -> back to {WRITER_LABEL[state['writer']]} "
                   f"for a revision (attempt {state['attempt'] + 1} of {MAX_ATTEMPTS})")
        else:
            msg = f"FAIL ({'; '.join(c['check'] for c in failed)}) -> {MAX_ATTEMPTS} attempts used, returning the last draft"
        return {"checks": checks, "issues": [c["fix"] for c in failed], "passed": not failed, "trace": _log(state, "VALIDATOR", msg)}

    def after_validation(state: PostState) -> str:
        """Finish when the post passed (or attempts are used up); otherwise hand back to the SAME writer."""
        if state["passed"] or state["attempt"] >= MAX_ATTEMPTS:
            return END
        return pick_writer(state)

    g = StateGraph(PostState)
    g.add_node("router", router)
    g.add_node("tech_writer", writer_node(write_tech, "Tech Writer"))
    g.add_node("general_writer", writer_node(write_general, "General Writer"))
    g.add_node("validator", validator)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", pick_writer, ["tech_writer", "general_writer"])        # the conditional handover
    g.add_edge("tech_writer", "validator")
    g.add_edge("general_writer", "validator")
    g.add_conditional_edges("validator", after_validation, ["tech_writer", "general_writer", END])
    return g.compile()


def run_agent(graph, topic: str, language: str = "English", verbose: bool = True) -> dict:
    """Run the agent for one (topic, language) and print each step as it happens. Returns the final state."""
    if not topic or not topic.strip():
        raise ValueError("Please give a topic.")
    init = {"topic": topic.strip(), "language": (language or "English").strip(), "trace": []}
    final, shown = dict(init), 0
    for update in graph.stream(init, stream_mode="updates"):       # one update per node, in execution order
        for _node, delta in update.items():
            final.update(delta)
            if verbose:
                for line in final["trace"][shown:]:
                    print(line)
                shown = len(final["trace"])
    return final

def main(argv=None) -> int:
    """Command line: python linkedin_post_agent.py --topic "AI in Healthcare" --language English"""
    import argparse
    ap = argparse.ArgumentParser(description="Generate a LinkedIn post with a routing agent (Tech Writer vs General Writer).")
    ap.add_argument("--topic", help='for example "AI in Healthcare"')
    ap.add_argument("--language", help="for example English, Spanish, Bengali (default: English)")
    args = ap.parse_args(argv)
    topic = args.topic or input("Topic: ")
    language = args.language or input("Language [English]: ") or "English"

    try:
        api_key = get_secret(SECRET_NAME)
        model = pick_model(api_key)
    except RuntimeError as e:          # bad key, or no usable model: a one-line message instead of a traceback
        print(f"Error: {e}")
        return 2
    print(f"Model: {model}\n")
    classify = make_classifier(make_llm(model, api_key, temperature=0))
    writer_llm = make_llm(model, api_key)
    graph = build_graph(classify, make_writer(writer_llm, TECH_PERSONA), make_writer(writer_llm, GENERAL_PERSONA))

    result = run_agent(graph, topic, language)
    print("\n" + "=" * 72 + f"\nLinkedIn post ({result['category']} topic, {language})\n" + "=" * 72)
    print(result["post"])
    print("=" * 72)
    if not result["passed"]:
        print("Warning: the post still fails these checks:", "; ".join(c["check"] for c in result["checks"] if not c["ok"]))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
