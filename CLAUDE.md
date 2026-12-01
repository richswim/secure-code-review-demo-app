# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A demo RAG chatbot for secure code review. A Streamlit UI takes a directory of Python code, runs Bandit over it, embeds the code plus the Bandit report into a vector store, and answers security questions about it with a local LLM served by Ollama.

## Commands

Dependencies are managed with Pipenv (Python 3.11.8). There is no README, linter config, or test suite for the app itself (`pytest` is only a dev dependency; `data/code_to_review/test_app.py` belongs to the sample target app, not this project).

```bash
pipenv install --dev                        # install dependencies
pipenv run streamlit run code_reviewer/app.py   # run the UI on :8501 (run from the repo root)
docker compose up                           # ollama (:11434) + chroma (:8000) + the app (:8501)
pipenv run python code_reviewer/bandit_executor.py   # run Bandit standalone -> data/bandit/bandit_report.txt
```

Runtime requirements for the app:

- `.env` in the repo root with `OPENAI_API_KEY` (embeddings use `OpenAIEmbeddings`, even though chat is local).
- An Ollama server on `localhost:11434` with the `gemma:7b` model pulled (`ollama pull gemma:7b`).
- The `bandit` CLI on `PATH` (installed by Pipenv).

## Architecture

The live application is only three files; everything else in `code_reviewer/` is an experiment.

- `code_reviewer/app.py` — Streamlit entry point. Holds a single `ChatCode` instance and the message list in `st.session_state`. Entering a directory path in the first text input triggers `ChatCode.clear()` + `ChatCode.ingest(path)`; the second input calls `ChatCode.ask()`. It appends the repo root to `sys.path` so `code_reviewer.*` absolute imports work when launched via `streamlit run`.
- `code_reviewer/chat_secure.py` — `ChatCode`, the RAG pipeline. `ingest(path)`:
  1. loads `**/*.py` under `path` and splits with a Python-aware `RecursiveCharacterTextSplitter` (500/100),
  2. calls `bandit_process(path)`, then loads the resulting report from `data/bandit/*.txt` and splits it,
  3. tags every chunk with `metadata["type_of_data"]` (`code` / `bandit` / `owasp`),
  4. builds an **in-memory** Chroma store with OpenAI embeddings and an MMR retriever (k=6),
  5. assembles the LCEL chain `{context: retriever, question} | prompt | ChatOllama(gemma:7b) | StrOutputParser`.
- `code_reviewer/bandit_executor.py` — shells out to `bandit -r <path> -f txt -o data/bandit/bandit_report.txt`. Bandit exits non-zero when it finds issues, so the "Error:" print is expected on vulnerable code; the report is still written.

Unfinished pieces inside `ChatCode`: `_process_owasp_md` exists but is not called from `ingest`, and the OWASP retriever and `ConversationBufferMemory` wiring are commented out — the chat currently has no OWASP context and no conversation history.

### Experimental / standalone scripts (not imported by the app)

- `create_db.py` / `query_data.py` — an earlier approach using a **persistent** Chroma DB in `./chroma` (collection `OWASP_10`) queried with `ChatOpenAI` in a CLI loop. `create_db.py` is currently broken: `generate_data_store` calls `load_documents()` without its required arguments, and it imports `from logger import logger`, so it only resolves when run from inside `code_reviewer/`. Before fixing it, note that `save_to_chroma` does `shutil.rmtree(path)` where `path` is the *source documents* directory passed down from `main()`, not `CHROMA_PATH` — fixing only the call signature would delete the source data.
- `chromadb_client.py` — smoke test against the Chroma HTTP server from docker-compose (`localhost:8000`); runs on import.
- `code_reviewer_v2.py` — FAISS + OpenAI `RetrievalQA` one-shot script using deprecated `langchain.*` import paths; runs on import.
- `compare_embeddings.py`, `stuff.py` — scratch files.

### Data directories

- `data/` is untracked in git. `data/code_to_review/` is a deliberately vulnerable Flask app used as the review target, `data/OWASP_10/` holds the OWASP Top 10 2021 markdown, and `data/bandit/` is the Bandit output location (overwritten on every ingest).
- `chroma/` and `data/ollama/` are gitignored.

## Gotchas

- **Hardcoded absolute paths.** `/Users/ricardo/DEV/secure-code-review-demo-app/...` is hardcoded in `chat_secure.py` (Bandit and OWASP loader paths), `app.py` (input label), `bandit_executor.py`, `code_reviewer_v2.py`, and the bind mount in `docker-compose.yaml`. Most modules already define `BASE_PATH`; prefer it when touching these.
- **Docker setup is inconsistent.** The Dockerfile `CMD` is malformed (`streamlit code_reviewer/run app.py`); compose overrides it with a working command. Compose references `docker/secure_code_app/Dockerfile` but the directory is `Docker/` (works only on case-insensitive filesystems). Inside the container the hardcoded host paths don't exist, `data/bandit` isn't copied, and `ChatOllama` defaults to `localhost` rather than the `ollama-container` service, so ingest/chat will not work in Docker without changes.
- The Chroma server container from compose is not used by the app — `ChatCode` uses an in-process, in-memory Chroma instance that is rebuilt on every ingest.
- `Pipfile` pins nothing (`"*"` everywhere) and `Pipfile.lock` is untracked, so LangChain import paths in this code may be deprecated or removed in a fresh install.
