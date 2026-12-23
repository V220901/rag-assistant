# PolicyDesk

[![checks](https://github.com/V220901/rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/V220901/rag-assistant/actions/workflows/ci.yml)

A retrieval-augmented generation (RAG) assistant that answers questions from
policy documents, cites the file and page, and only searches what the signed-in
user's role is allowed to read.

**Live demo:** https://policydesk-3hik.onrender.com (login required; the free
server takes about a minute to wake up)

### Demo accounts

Throwaway logins for public documents only.

| Username | Password | Can read |
|---|---|---|
| `demo_public` | `read-xs7kjfb6` | Labour law guides |
| `demo_admin` | `full-zds76b8m` | All documents, including IRS and NIST guides |

Ask "What is the minimum length for a password that the user picks?" as
`demo_public` (it says it does not know), then as `demo_admin` (it answers).

## Features

- **Cited answers:** every answer lists its source file, page and passage.
- **Role-based access:** `public`, `hr` and `admin` roles, filtered during search.
- **Hybrid retrieval:** vector search and BM25, merged with reciprocal rank fusion.
- **Refuses to guess:** says it does not know, and shows no sources, when the
  documents do not contain the answer.
- **Scanned pages:** OCR for pages that are only images.
- **Measured quality:** golden dataset, Recall@k and Ragas.

## Results

35 questions over 7 documents (366 pages). One change was measured: dense vector
search (before) against hybrid search (after).

| Recall@k | Before | After |
|---|---|---|
| 1 | 0.37 | 0.46 |
| 3 | 0.66 | 0.74 |
| 5 | **0.77** | **0.89** |
| 10 | 0.86 | 0.91 |

| Ragas (top 5, no LLM) | Before | After |
|---|---|---|
| Context recall | 0.61 | 0.70 |
| Context precision | 0.46 | 0.54 |

Recall@k counts a hit when the correct page is retrieved. Ragas compares chunks,
so it is stricter.

### Answer quality

Measured with the written answers from Groq `gpt-oss-120b`.

| Check | Result |
|---|---|
| Unanswerable or forbidden questions refused | 8 of 8 |
| Answerable questions answered (not refused) | 9 of 9 |
| Ragas faithfulness, mean over 9 answers | 0.90 |

These are small samples, and one run each. The same model writes and judges the
answers, so treat faithfulness as a sanity check, not independent proof.
Details are in [`eval/`](eval).

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDFs by role] --> B[Text extraction and OCR] --> C[Chunking] --> D[Embeddings] --> E[(Qdrant)]
    end
    subgraph Query
        Q[Question and signed role] --> F[Role filter]
        F --> G[Vector search]
        F --> H[BM25 search]
        G --> I[Rank fusion]
        H --> I
        I --> J[LLM answer with citations]
    end
    E --> G
    E --> H
```

## Tech stack

| Area | Tools |
|---|---|
| API and UI | Python, FastAPI, HTML and JavaScript |
| Retrieval | Qdrant (embedded), FastEmbed `bge-small-en-v1.5`, rank-bm25 |
| Documents | PyMuPDF, RapidOCR |
| Generation | Groq `gpt-oss-120b`, or Claude |
| Evaluation | Recall@k, Ragas |
| Delivery | pytest, GitHub Actions, Docker, Render |

## Quick start

Requires Python 3.12 or newer. On Windows, keep the folder path short.

```bash
git clone https://github.com/V220901/rag-assistant.git
cd rag-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
python src/rag/ingest.py
uvicorn api:app --app-dir src/rag
```

Set `APP_USERS` in `.env` before starting; the terminal then shows the local
address to open.

**No installation needed:** [open the live demo](https://policydesk-3hik.onrender.com).

## Configuration

| Variable | Purpose |
|---|---|
| `APP_USERS` | Logins, as `name:password:role,...` |
| `JWT_SECRET` | Signs login tokens. Random if unset, so logins end on restart |
| `GROQ_API_KEY` | Written answers through Groq |
| `ANTHROPIC_API_KEY` | Written answers through Claude, used if no Groq key |

Without an LLM key the app returns the closest passages. Chunk size, top-k and
retrieval mode are in [`src/rag/config.py`](src/rag/config.py).

## API

| Endpoint | Description |
|---|---|
| `POST /login` | `{username, password}` returns a token and role |
| `POST /ask` | `{question}` with a bearer token returns an answer and citations |

## Testing and evaluation

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python eval/evaluate.py          # Recall@k
python eval/ragas_eval.py        # Ragas context metrics
python eval/refusal_eval.py      # refusals (needs an LLM key)
python eval/faithfulness_eval.py # faithfulness (needs a Groq key)
```

GitHub Actions runs the tests and a Docker build on every push. The tests use
stand-ins for the LLM APIs.

## Project structure

```
data/raw/<role>/   documents; the folder name sets who may read them
src/rag/           ingestion, retrieval, answering, API
static/            web page
eval/              golden dataset, evaluation scripts, results
tests/             automated tests
```

## Deployment

See [DEPLOY.md](DEPLOY.md).

## Security

- The role comes from a signed token, never from the browser.
- Restricted chunks are filtered out before retrieval.
- Secrets are read from the environment and are not committed.
- Each user is limited to 30 questions an hour.
- Questions and retrieved passages are sent to the LLM provider.

## Data

US federal government publications: family leave and wage law (dol.gov),
employer tax, benefits and travel (irs.gov), digital identity and incident
handling (nist.gov). Role assignments are made up for the demo. To use your own
documents, add them under `data/raw/<role>/` and run ingestion again; Git
ignores added PDFs.
