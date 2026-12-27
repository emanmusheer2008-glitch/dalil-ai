# Dalil AI · دليل

![Dalil](docs/screenshots/banner.jpg)

**[Live demo](https://emanmusheer2008-glitch.github.io/dalil-ai/)** · **[API docs](https://emanmusheer2008.pythonanywhere.com/docs)** · **[How the search works](docs/methodology.md)**

Saudi public services are spread across many agency websites, and a general chatbot can invent a fee or a rule. Dalil ("guide" in Arabic) answers in Arabic or English from official text only, and links every answer to the page it came from.

| English | العربية |
|---|---|
| ![Dalil home page in English](docs/screenshots/home-english.jpg) | ![Dalil home page in Arabic](docs/screenshots/home-arabic.jpg) |

## How it works

`question → remove personal data → search 910 official records → AI explains the evidence → check every claim → answer with sources`

- **910 official service records** from 11 Saudi government sources, including Absher, ZATCA and the Ministry of Commerce. Each one keeps its official link, capture date and a SHA-256 fingerprint.
- **Everyday questions work**, including Gulf Arabic such as «ابي احجز اسم تجاري».
- **The AI explains, it does not decide.** Gemini only sees the official text. Any point without a source, any number that is not in the text and any generated link is removed before the answer is shown.
- **It says when it doesn't know.** If the evidence is missing, Dalil says so or shows related official links.
- **Private by design.** ID, card, IBAN, OTP and passport numbers are removed before anything reaches the AI.

## What happens to an AI answer

Every answer from Gemini goes through these checks before anyone sees it:

| Check | Rule |
|---|---|
| Source | every claim must cite a real passage in the records |
| Numbers | every number must appear in the official text |
| Links | links written by the AI are rejected; they come only from the records |
| Language | the answer must be in the language requested |
| Backup | if nothing passes, or Gemini is down, Dalil shows the official text word for word |

This is what a real answer looks like, with its official sources beside it:

| English | العربية |
|---|---|
| ![English answer with numbered official sources](docs/screenshots/answer-english.png) | ![Arabic answer with its official source](docs/screenshots/answer-arabic.png) |

## Results

Tested on 141 questions kept aside from tuning: 120 with an answer in the records and 21 without.

| | |
|---|---:|
| Right service ranked first | **76.7%** |
| Right service in the top 3 | **86.7%** |
| Confident answers that were correct | **93.0%** |
| Unanswerable questions answered confidently | 1 of 21 |

A second check used 13 high-demand questions on iqama, traffic, licences and passports. Before the Absher records were added, Dalil found none of them. After adding 111 Absher services it found 11 of 13 first, and all 13 in the top 3. The cost was a small drop on the main test, from 89.2% to 86.7% in the top 3, and two answers in the second check were still confidently wrong.

How it got here:

| Version | What changed | Top 3 |
|---|---|---:|
| V1 | 73 Ministry of Commerce services | 82.6% |
| V2 | 799 records from 10 agencies and a new 250-question test | 93.3% |
| V3 | rebuilt without PyTorch so it runs on free hosting in about 0.3 GB of memory | 89.2% |
| V4 | AI explanations with the checks above | 89.2% |
| V4.1 | 111 Absher services added | 86.7% |

V1 used its own smaller test, so its number is not directly comparable. The later drops are the price of a lighter system and wider coverage.

## Limits

- 910 services is not every Saudi service. Replacing a lost iqama, for example, had no official page that could be collected.
- Some questions fit two services. "Renew my iqama" matches both the employer and the individual version.
- The records were captured in September and October 2026, so always confirm on the official page.
- An AI-written answer takes a few seconds, sometimes up to about 12.

## Try the API

```bash
curl -X POST https://emanmusheer2008.pythonanywhere.com/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "How can I check my traffic violations?"}'
```

It returns the answer, the official sources and a list of anything that could not be verified. The first request after a restart can take a few seconds.

## Run it

```bash
git clone https://github.com/emanmusheer2008-glitch/dalil-ai.git
cd dalil-ai
pip install -r requirements-prod.txt
python -m uvicorn api.main:app --port 8000   # http://127.0.0.1:8000/docs
```

Set `GEMINI_API_KEY` to turn on the AI explanations. Without it, Dalil returns the official text word for word.

**Tests:** `pip install -r requirements-dev.txt`, then `python -m pytest -q` (174 tests).

## Where things are

| | |
|---|---|
| [`src/`](src/) | data collection, search, AI layer and evaluation |
| [`api/`](api/) | FastAPI service, described in [`docs/API.md`](docs/API.md) |
| [`data/evaluation/`](data/evaluation/) | test questions and results for every version |
| [`docs/data_provenance.md`](docs/data_provenance.md) | where the records came from |
| [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md) | problems found along the way and how they were fixed |

**Built with:** Python, FastAPI, scikit-learn, BM25, multilingual MiniLM embeddings, Google Gemini and pytest. The API runs on PythonAnywhere and the website on GitHub Pages.

---

Independent student project by **Eman Musheer**. Dalil is not affiliated with or endorsed by the Government of Saudi Arabia, and it is not an official government service. Built with AI assistance.

«دليل» مشروع تعليمي مستقل، وليس تابعاً للحكومة السعودية أو معتمداً منها، وليس خدمة حكومية رسمية.
