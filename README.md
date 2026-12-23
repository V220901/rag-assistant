# PolicyDesk: a RAG assistant with a golden dataset

Question answering over messy public PDFs, with page citations and role-based
access. It measures retrieval before and after one change.

## Results

35 questions over 7 documents (366 pages). The one change: **vector search** ->
**hybrid search** (vectors + BM25 keywords, merged with reciprocal rank fusion).

| Recall@k | before (dense) | after (hybrid) |
|---|---|---|
| 1 | 0.37 | 0.46 |
| 3 | 0.66 | 0.74 |
| 5 | **0.77** | **0.89** |
| 10 | 0.86 | 0.91 |

| Ragas (top 5, no LLM) | before | after |
|---|---|---|
| context recall | 0.61 | 0.70 |
| context precision | 0.46 | 0.54 |

Ragas scores chunk-level matches, so it is stricter than page-level Recall@k.

## How it works

    PDFs in data/raw/<role>/
      -> text per page (OCR for scanned pages)
      -> 800-character chunks, 150 overlap
      -> bge-small embeddings -> Qdrant (file, page, role stored with each chunk)

    question + signed-in user's role
      -> vector search and BM25, both filtered by role
      -> top 5 chunks -> an LLM (Groq or Claude) writes a cited answer (optional)

The role comes from a signed token, not from the browser, and the filter is
applied during search, so forbidden chunks are never retrieved.

## Run it

Python 3.12 or newer. On Windows, keep the folder path short.

    python -m venv .venv
    .venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt
    python src/rag/ingest.py
    copy .env.example .env          (Linux/macOS: cp .env.example .env)

Set `APP_USERS` in `.env`, then:

    uvicorn api:app --app-dir src/rag

Open http://127.0.0.1:8000. For written answers set `GROQ_API_KEY` or `ANTHROPIC_API_KEY`; without either, the app shows the
matching passages instead of a written answer.

## Test and evaluate

    pip install -r requirements-dev.txt
    python -m pytest -q
    python eval/evaluate.py
    python eval/ragas_eval.py

Deployment: see [DEPLOY.md](DEPLOY.md).

## Documents

In `data/raw/<role>/`. They are US federal government publications; the role
given to each one is made up for the demo.

| Role | File | Source |
|---|---|---|
| public | employeeguide.pdf, wh1282.pdf | dol.gov (family leave, wage and hour law) |
| hr | p15.pdf, p15b.pdf, p463.pdf | irs.gov (employer tax, benefits, travel) |
| admin | NIST.SP.800-63b.pdf, NIST.SP.800-61r2.pdf | nvlpubs.nist.gov (identity, incidents) |

To use your own documents, put them in those folders and run ingestion again.
Git ignores any PDF you add.

## Limitations

- The golden questions were drafted with AI assistance. A script checks that
  each evidence phrase is on the cited page. A human review is still pending.
- 35 questions is a small set: one question is about 3 points.
- `eval/unanswerable.json` lists questions the app should decline. They have not
  been scored, because that needs an LLM key.
- The automated tests use stand-ins for the Groq and Claude APIs.
- The demo login keeps users in an environment setting. It is not meant for
  real sensitive data.
