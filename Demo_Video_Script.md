# Demo video script (target length: 2:30)

Record your screen with the notebook open in Colab, with the **left sidebar closed** and the browser zoom at about 110 % so the text is readable. Speak in English, or Bengali if your instructor allows it.

**Before you record:** run the whole notebook once so the model is chosen and the packages are installed; then, for the video, re-run only the cells shown below (the form cells run in about 10-30 seconds each; the exact time depends on the API).

| Time | What to show | What to say (adapt to your own words) |
|---|---|---|
| 0:00 - 0:25 | Top of the notebook, then scroll to the **graph diagram** cell (Section 3) | "This is my AI-powered LinkedIn post generator. A router agent classifies the topic as Tech or General. A conditional handover then sends it to the Tech Writer or the General Writer, and a validator checks the post before it is returned." |
| 0:25 - 1:15 | **Example 1** form cell: point at the inputs (topic *Generative AI in Software Development*, language *English*), click run | "Input one: a technology topic in English. Watch the trace: the router classifies it as Tech and gives its reason; the handover sends it to the Tech Writer; the validator passes the draft. Here is the final post: three short paragraphs, professional tone, and it ends with a question." |
| 1:15 - 2:05 | **Example 2** form cell: topic *Remote Work Productivity*, language *Bengali*, run | "Input two: a general topic in Bengali. This time the router says General, so the General Writer is used. The post is written fully in Bengali, again with short paragraphs and a closing question." |
| 2:05 - 2:30 | Scroll to the **validator table** under a result, then the **summary table** at the end | "The validator checks paragraph count, length, the closing question, plain text and the language. If a check fails, the post goes back to the same writer for a rewrite, at most three drafts. This table summarises both runs: topic, router decision, writer used and number of drafts." |

**Do not** fake or edit the outputs: record the real run. If a draft needed a revision, that is a good thing to show: point at the validator line that says "back to ... for a revision".

## How to record on Windows

* **Xbox Game Bar:** open the notebook window, press `Win + Alt + R` to start and again to stop (the file goes to `Videos\Captures`). It records one window and your microphone.
* **OBS Studio** (free) works too: add a "Window Capture" source, add your microphone, press Start Recording.

## Before you submit

* Length 2-3 minutes; check that the inputs, the routing lines and the final post are all readable in the video.
* Upload as a file or to Google Drive / YouTube (unlisted) and make sure the link is viewable by anyone with the link.
