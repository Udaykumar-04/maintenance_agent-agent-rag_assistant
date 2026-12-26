# AI Developer Technical Assessment: Industrial Maintenance Assistant

- **Task 1, Intelligent Maintenance Agent:** complaint -> category + priority -> validated JSON -> SQLite
- **Task 4, RAG Assistant:** question -> ChromaDB retrieval -> answer limited to retrieved text, with sources

Each task runs on its own; `app.py` puts both in one UI.

## Setup
Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Run
```bash
python -m task1_maintenance_agent.main "Smoke is coming from the control panel"
python -m task1_maintenance_agent.main --history
python -m task4_rag_assistant.main "What causes excessive motor vibration?"
streamlit run app.py
pytest              # no Ollama needed
python evaluate.py  # labelled examples against your model
```

### Offline demo mode (no model needed)
`APP_MODE=offline streamlit run app.py`
(PowerShell: `$env:APP_MODE="offline"; streamlit run app.py`)

It replaces the LLM with keyword rules and sentence extraction, and embeddings with
word hashing. It exists to check the plumbing. **It is not AI and does not meet the
assessment's LLM requirement by itself.**

## Configuration
Set as environment variables: `APP_MODE`, `OLLAMA_URL`, `LLM_MODEL`, `EMBED_MODEL`,
`TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MIN_SIMILARITY` (defaults in `common/config.py`).

## How it works
**Task 1** (`task1_maintenance_agent/`)
1. Input is checked (not empty, at most 2000 characters).
2. The LLM is called with a JSON schema; Pydantic validates the reply.
3. Invalid output is retried once, then stored as `Unknown` with `needs_review`.
4. A safety rule raises hazards (smoke, fire, sparks, stopped production) to `High`.
5. The result is saved with a parameterised query; table constraints reject bad values.

This is a controlled single-agent workflow, not an open-ended autonomous agent.

**Task 4** (`task4_rag_assistant/`)
1. Documents are split by section, then into 500-character chunks with 80 overlap.
2. Chunks are embedded and stored in ChromaDB (cosine similarity).
3. The top 3 chunks are retrieved and logged; weak matches are dropped.
4. The LLM answers from those passages and cites them.
5. No match, `answerable: false`, or no valid citation gives a fixed refusal.

## Layout
| Path | Contents |
|---|---|
| `common/` | settings and Ollama client |
| `task1_maintenance_agent/` | schemas, prompts, rules, database, agent, CLI |
| `task4_rag_assistant/` | chunking, embeddings, vector store, pipeline, CLI |
| `documents/` | self-written knowledge base (illustrative, not for real equipment) |
| `tests/` | automated tests |
| `sample_outputs/` | sample inputs and outputs |
| `docs/` | assumptions, trade-offs, production improvements |

## Sample inputs and outputs
See `sample_outputs/`. The `engine` field says what produced each result. The committed
files were generated in **offline mode**; run `python make_samples.py` with Ollama
running to replace them with LLM outputs.
