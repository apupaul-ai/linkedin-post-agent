**Colab notebook:** <https://colab.research.google.com/drive/1Suir65s01JRFsPk-uLJ4Wq9SkPxBLeHR?usp=sharing>
**Demo video:** <https://drive.google.com/file/d/1XmEU4whAjqU_Z4LYXKgdO43fUqRi7TO5/view?usp=sharing>

# AI-Powered LinkedIn Post Generator

A **LangChain / LangGraph agent** that writes a professional LinkedIn post from a **topic** and a **language**.
A *router agent* classifies the topic as **Tech** or **General**, a *conditional handover* sends it to the matching
*writer agent*, and a *validator* checks the result (and asks for a rewrite when it is not good enough).

Author: Apu Paul (Ostad AI/ML Bootcamp assignment)

## What is in this repository

| File | Purpose |
|---|---|
| `LinkedIn_Post_Agent_ApuPaul.ipynb` | Google Colab notebook: the agent, two demo runs (Tech/English and General/Bengali), routing check |
| `linkedin_post_agent.py` | The same agent as a Python module with a command-line interface |
| `tests/test_logic.py` | Offline unit tests (routing, handover, validator, retry loop; no API key needed) |
| `Demo_Video_Script.md` | Shot list and narration for the 2-3 minute demo video |
| `requirements.txt` | Dependencies |

## Agent workflow

```mermaid
flowchart TD
    U([User input: topic + language]) --> R["ROUTER agent<br/>LLM classifies the topic: Tech or General"]
    R -->|"conditional edge: category == Tech"| T["TECH WRITER agent"]
    R -->|"conditional edge: anything else"| G["GENERAL WRITER agent"]
    T --> V["VALIDATOR<br/>8 rule-based checks"]
    G --> V
    V -->|"all checks pass"| F([Final LinkedIn post])
    V -->|"fail, drafts left: back to the same writer with the problems listed"| T
    V -->|"fail, drafts left"| G
    V -->|"fail, 3 drafts used"| F
```

Step by step:

1. **Input.** The user gives a topic (for example "AI in Healthcare") and a language (for example Bengali).
2. **Router agent.** One LLM call with a typed answer (`TopicRoute`: `category` = `Tech` or `General`, plus a one-sentence `reasoning`). It runs at temperature 0 so the decision is repeatable.
3. **Conditional handover.** The plain-Python function `pick_writer` is attached to the graph as a *conditional edge*: `Tech` goes to the **Tech Writer**, every other value goes to the **General Writer**.
4. **Writer agent.** Both writers receive the same hard rules (language, 2-4 short paragraphs, hook, closing question, plain text, no invented statistics) but a different persona:
   * **Tech Writer**: a senior engineer writing for technology professionals; precise, one concrete insight or trade-off, honest about risks.
   * **General Writer**: a career communicator writing for a broad professional audience; warm, relatable, one practical takeaway.
5. **Validator.** A rule-based quality gate (below). If a check fails, the problems are sent back to the **same** writer together with its previous draft, and it rewrites. At most 3 drafts are made; if the third one still fails, it is returned and the failing checks are reported instead of hidden.
6. **Output.** The final post, plus a numbered trace of every step (router decision, handover, writer, validator) and the validator report.

## Routing logic

The router prompt defines two classes:

* **Tech**: the post would mainly explain or discuss a technology (software, AI/ML, data, cloud, cybersecurity, programming, hardware, networks, tech-industry trends).
* **General**: everything else (careers, leadership, productivity habits, health, finance, marketing, education, personal growth), even when technology is only a tool or backdrop.

The deciding question is: *would the post mainly teach or discuss a technology?* Examples given to the model: "AI in Healthcare" is Tech (AI is the subject), "Remote Work Productivity" is General (habits, not a technology), "Time-management tips for developers" is General (it is about habits).

Classification is a judgement, so some topics are borderline. The router always returns its reason, and the notebook's routing table compares the router with my own labels on eight topics, including borderline cases where a disagreement is not necessarily a mistake.

## Validation rules (applied to every draft)

| Check | Rule |
|---|---|
| Paragraphs | 2 to 4, separated by a blank line |
| Short paragraphs | at most 60 words each |
| Length | 50 to 250 words in total |
| Closing question | the post ends with a question mark |
| No hashtags | none allowed |
| Plain text | no bullet lists, numbered lists, headings or bold markup |
| No emojis | none allowed |
| Language | Bengali: at least 50 % of the letters are Bengali script. Other listed languages: `langdetect` must agree. Languages not in `LANG_CODES` are not auto-checked |

All thresholds are constants at the top of the code (`MAX_ATTEMPTS`, `MAX_PARAGRAPH_WORDS`, ...).

## Run it

### Google Colab (recommended)

1. Get a free Gemini API key at <https://aistudio.google.com/apikey>.
2. Open `LinkedIn_Post_Agent_ApuPaul.ipynb` in Colab. In the left sidebar open **Secrets** (key icon), add `GEMINI_API_KEY`, paste the key and switch on **Notebook access**.
3. **Runtime → Run all.** Edit the form fields of an example cell (topic, language) and re-run to try your own input.

### Local command line

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"          # Windows PowerShell:  $env:GEMINI_API_KEY="your-key"
python linkedin_post_agent.py --topic "AI in Healthcare" --language English
python linkedin_post_agent.py              # without arguments it asks for the topic and the language
```

The API key is read from Colab Secrets or the environment and is never written in the code. The Gemini model is picked automatically: the code lists the models available to the key, tries the newest stable Flash model first and falls back to the next one if it is not available. Set `LLM_MODEL` to force a specific model.

### Tests

```bash
pytest -q
```

The tests use fake agents instead of a language model, so they need no key and no internet. They cover the conditional handover (Tech goes only to the Tech Writer, General only to the General Writer, unknown categories default to General), each validator rule, the revision loop (same writer, previous draft and feedback passed back) and the stop after the maximum number of drafts.

## Console trace (format only)

Each run prints a live trace like this (`<...>` stands for the real values of that run):

```
[1] ROUTER         topic classified as <Tech|General>: <one-sentence reason>
[2] HANDOVER       category '<Tech|General>' -> <Tech Writer|General Writer>
[3] <WRITER NAME>  draft 1 written in <language> (<n> words, <k> paragraph(s))
[4] VALIDATOR      PASS - all 8 checks met
```

When a draft fails, the validator line names the failed checks and the trace continues with a revised draft from the same writer.

## Design decisions and limitations

* **LangGraph for the agent graph.** LangGraph is LangChain's library for agent workflows; it gives the conditional edges, the retry loop and a drawable graph. Models are LangChain chat models (`langchain-google-genai`).
* **Typed router output** (Pydantic) instead of parsing free text, so the router cannot return an invalid label.
* **Dependency injection.** `build_graph` receives the router and writer functions, which is what makes the offline tests possible.
* **The validator checks form, not facts.** Writers are told not to invent statistics or quotes, but a person should read a post before publishing it.
* **Language detection** is exact for Bengali (script) and statistical for Latin-script languages.
* **LLM output varies** between runs; free API tiers can rate-limit (calls are retried automatically).
