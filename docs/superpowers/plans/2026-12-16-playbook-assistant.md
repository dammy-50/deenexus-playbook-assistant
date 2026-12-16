# DeeNexus Playbook Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a retrieval-augmented assistant that answers learners' questions from the DeeNexus playbooks, with citations, a small tool-using agent, and an evaluation harness that produces CV-ready metrics.

**Architecture:**
- The playbook HTML sources are parsed into heading-aware chunks.
- The chunks are embedded with an API embedding model and stored in two places: a NumPy vector store written from scratch, and pgvector on Supabase, so the two can be compared.
- A FastAPI service retrieves the relevant chunks and generates a cited answer with a pluggable LLM (Gemini by default, Claude as an option). An agent layer adds tools (search, find lesson, quiz) and conversation memory.
- Heavy steps (embedding, evaluation) run in Colab notebooks; tests run offline with fake embedders and fake LLMs.

**Tech Stack:** Python 3.11+, NumPy, BeautifulSoup4, pypdf, FastAPI + Uvicorn, httpx, google-genai, anthropic (optional), psycopg + pgvector, pytest, Docker, GitHub Actions, Google Colab.

**Spec:** Agreed in the conversation of 16 Dec 2026 and summarised in `cv-portfolio-kit-2026-12-16.md` §4 (Project A). The source material is the DeeNexus playbooks the user owns.

## Global Constraints

- Repository: `C:\Users\USER\Desktop\deenexus-playbook-assistant`, branch `main`. Nothing is pushed to GitHub, and nothing is deployed, without the user's explicit OK.
- Sources indexed (current editions only; skip anything in "Older versions"):
  - `LMS/course-resources/machine-learning/source/ml_playbook.html`
  - `LMS/course-resources/data-analytics/playbook/playbook_python.html`
  - `LMS/course-resources/data-analytics/playbook/playbook_excel.html`
  - `LMS/course-resources/data-analytics/playbook/workflow.html`
  - `Desktop/DeeNexus Playbooks/3 AI for Everyday Work/DeeNexus-AI-for-Everyday-Work-Guide.pdf` (PDF only)
- Secrets come only from environment variables: `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `DATABASE_URL`. A `.env.example` lists the names; `.env` is git-ignored.
- Model names live in `config.py` and nowhere else. Defaults: embeddings `gemini-embedding-001`, generation `gemini-2.5-flash`, optional Claude `claude-sonnet-5-5`. Check the Gemini names against current documentation before the first Colab run.
- The whole test suite runs offline: no network and no API keys.
- Colab first: every notebook starts by cloning the repo, running `pip install -e .`, and reading keys from Colab Secrets (`google.colab.userdata`).
- British English in all user-facing text. The README and case study go through the `agentic-humanizer` and `humanizer-plus` skills before publishing.
- The laptop has no Docker and 8.9 GB free on C:, so Docker builds run only in GitHub Actions.

## Review Focus

1. **Question not covered by the playbooks** ("What's the capital of France?"): answer "I couldn't find that in the DeeNexus playbooks" with no invented citation. Test: `test_answer_refuses_below_threshold` (Task 6).
2. **Same text in the Python and Excel editions:** results should not return near-identical chunks twice. Test: `test_search_dedupes_near_duplicates` (Task 5).
3. **Gemini rate limit (HTTP 429) during indexing or answering:** retry with backoff 3 times, then raise a clear `EmbeddingError` or `LLMError` message. The API returns 503 with that message. Tests: `test_embedder_retries_on_429` (Task 4), `test_api_returns_503_on_llm_error` (Task 8).
4. **Empty or huge question** (empty string, or more than 2,000 characters): the API returns 422 with a readable message. Test: `test_ask_rejects_empty_and_oversized` (Task 8).
5. **Pidgin or informal phrasing** ("how I go clean my data abeg"): retrieval should still find the cleaning section. Add this as an evaluation-set item tagged `informal` and report it separately (Task 9).

---

## File structure

```
deenexus-playbook-assistant/
  pyproject.toml            # package + deps + pytest config
  .env.example  .gitignore  README.md  Dockerfile
  .github/workflows/ci.yml
  src/playbook_assistant/
    config.py               # model names, paths, thresholds
    models.py               # Section, Chunk, Hit dataclasses
    ingest.py               # HTML/PDF -> Sections -> Chunks
    embeddings.py           # Embedder protocol, GeminiEmbedder, FakeEmbedder
    vectorstore.py          # NumpyVectorStore (from scratch)
    pgstore.py              # PgVectorStore (Supabase)
    retriever.py            # Retriever (embed query, search, dedupe)
    llm.py                  # LLM protocol, GeminiLLM, ClaudeLLM, FakeLLM
    answer.py               # grounded answer with citations / refusal
    agent.py                # tools + memory
    api.py                  # FastAPI app
    cli.py                  # build-index, ask
  eval/questions.jsonl  eval/run_eval.py
  notebooks/01_build_index.ipynb  02_evaluate.ipynb
  tests/fixtures/mini_playbook.html  tests/test_*.py
```

---

### Task 1: Package scaffold, data models and HTML ingestion

**Files:** Create `pyproject.toml`, `.gitignore`, `.env.example`, `src/playbook_assistant/{__init__,config,models,ingest}.py`, `tests/fixtures/mini_playbook.html`, `tests/test_ingest.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Section(source: str, title: str, heading_path: tuple[str, ...], text: str)`
  - `load_html(path: Path) -> list[Section]`
  - `load_pdf(path: Path) -> list[Section]`
  - `load_sources(paths: list[Path]) -> list[Section]`

- [ ] **Step 1: Write the failing tests.** The fixture is a small HTML page with `<h1>Guide</h1>`, two `<h2>`s, one `<h3>`, plus `<style>`, `<script>` and `<nav>` noise.
```python
def test_load_html_splits_on_headings():
    secs = load_html(FIXTURE)
    assert [s.heading_path for s in secs] == [("Guide","Clean the data"),("Guide","Clean the data","Missing values"),("Guide","Explore the data")]
def test_load_html_strips_style_script_nav():
    assert all("color:" not in s.text and "function(" not in s.text for s in load_html(FIXTURE))
def test_sections_carry_source_filename():
    assert {s.source for s in load_html(FIXTURE)} == {"mini_playbook.html"}
```
- [ ] **Step 2: Run** `pytest tests/test_ingest.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement.** Use BeautifulSoup. Walk h1–h3 in document order and keep a heading stack. A section's text is the visible text between its heading and the next heading of the same or higher level. Drop sections under 40 characters. In `load_pdf`, each page becomes one section with `heading_path=(title, f"Page {n}")`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: parse playbook HTML into heading-aware sections`

### Task 2: Chunking

**Files:** Modify `ingest.py`; Test `tests/test_chunking.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Chunk(id: str, source: str, heading_path: tuple[str, ...], text: str)`
  - `chunk_sections(sections, max_chars=1200, overlap=150) -> list[Chunk]`
- `id` is `sha1(source + "|" + "/".join(heading_path) + "|" + str(i))[:12]`, so ids stay stable between runs.

- [ ] **Step 1: Write the failing tests:**
  - `test_short_section_is_one_chunk`
  - `test_long_section_splits_on_paragraphs_with_overlap`: a 3,000-character section gives 3 chunks; each is ≤ 1,200 characters; the last 150 characters of chunk n appear at the start of chunk n+1.
  - `test_chunk_ids_are_stable`: two runs give the same ids.
  - `test_chunk_text_is_prefixed_with_heading_path`: the text starts with `"Guide > Clean the data\n"`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Split on blank lines first, then on sentences when a paragraph exceeds `max_chars`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: heading-aware chunking with overlap`

### Task 3: Vector store written from scratch

**Files:** Create `vectorstore.py`, extend `models.py`; Test `tests/test_vectorstore.py`

**Interfaces:**
- Produces:
  - `@dataclass Hit(chunk: Chunk, score: float)`
  - `class NumpyVectorStore`:
    - `__init__(dim: int)`
    - `add(chunks: list[Chunk], vectors: np.ndarray) -> None`
    - `search(query: np.ndarray, k: int = 5) -> list[Hit]`
    - `save(path: Path) -> None`
    - `@classmethod load(path: Path) -> NumpyVectorStore`

- [ ] **Step 1: Write the failing tests:**
  - `test_search_returns_nearest_by_cosine`: with three hand-made 3-dimensional vectors, the query `[1,0,0]` returns chunk A first with a score of about 1.0.
  - `test_add_rejects_wrong_dim`: raises `ValueError`.
  - `test_save_load_roundtrip`: identical search results after reload, using an `.npz` file plus a JSON metadata file.
  - `test_search_k_larger_than_store`: returns all items, with no error.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** L2-normalise vectors once on `add`. Search is a dot product followed by `np.argpartition` for the top k.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: from-scratch NumPy cosine vector store`

### Task 4: Embedders

**Files:** Create `embeddings.py`; Test `tests/test_embeddings.py`

**Interfaces:**
- Produces:
  - `class Embedder(Protocol)`, with `dim: int` and `embed(texts: list[str], task: Literal["document","query"]) -> np.ndarray`
  - `FakeEmbedder(dim=64)`: deterministic hashed bag-of-words, used in tests and CI.
  - `GeminiEmbedder(model=config.EMBED_MODEL, batch_size=64, client=None)`
  - `class EmbeddingError(Exception)`

- [ ] **Step 1: Write the failing tests:**
  - `test_fake_embedder_is_deterministic_and_similar_texts_closer`
  - `test_gemini_embedder_batches_requests`: an injected fake client records 3 calls for 130 texts.
  - `test_embedder_retries_on_429`: the fake client raises a 429 twice, then succeeds, and the result is returned. If it always returns 429, `EmbeddingError` is raised after 3 tries.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Use the `google-genai` client, with the task type mapped to `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`. Back off for 1 s, 2 s, then 4 s, with the sleep function injectable for tests.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: Gemini and fake embedders with retry`

### Task 5: Retriever and build-index command

**Files:** Create `retriever.py`, `cli.py`; Test `tests/test_retriever.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_sources`, `chunk_sections`, `Embedder`, `NumpyVectorStore`.
- Produces:
  - `Retriever(store, embedder, k=5, dedupe_threshold=0.95).search(question: str) -> list[Hit]`
  - CLI `python -m playbook_assistant.cli build-index --out index/ [--fake]`

- [ ] **Step 1: Write the failing tests:**
  - `test_retriever_finds_cleaning_section` (FakeEmbedder plus the fixture): "how do I handle missing values" returns the "Missing values" chunk as the top hit.
  - `test_search_dedupes_near_duplicates`: two chunks with identical text from different sources give only one hit.
  - `test_build_index_fake_writes_files`: the command writes `index/vectors.npz` and `index/chunks.json`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Fetch `k*3` candidates, drop any whose similarity to an already-kept candidate is at least `dedupe_threshold`, and return the top k. Use argparse for the CLI.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: retriever with dedupe and build-index CLI`

### Task 6: Grounded answer with citations

**Files:** Create `llm.py`, `answer.py`; Test `tests/test_answer.py`

**Interfaces:**
- Produces:
  - `class LLM(Protocol)`: `generate(system: str, messages: list[dict]) -> str`
  - `GeminiLLM`, `ClaudeLLM`, `FakeLLM(reply: str)`, and `class LLMError(Exception)`
  - `@dataclass Answer(text: str, citations: list[Citation], refused: bool)`, where `Citation(source: str, heading: str, chunk_id: str)`
  - `answer(question, retriever, llm, min_score=config.MIN_SCORE) -> Answer`

- [ ] **Step 1: Write the failing tests:**
  - `test_answer_includes_citations_for_used_chunks`: FakeLLM returns `"Use median imputation [1]."`; the citations list the source and heading of hit 1.
  - `test_answer_refuses_below_threshold`: when every hit is below `min_score`, `refused=True`, the text is `"I couldn't find that in the DeeNexus playbooks."`, citations are empty, and the LLM is never called.
  - `test_answer_drops_citation_numbers_not_in_context`: `"[7]"` is removed when only 5 chunks were provided.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** The prompt numbers the context chunks `[1]..[k]`. The system prompt says: answer only from the context, cite as `[n]`, and if the answer isn't in the context, say so. Parse citations with the regex `\[(\d+)\]`. `MIN_SCORE` defaults to `0.55` and is tuned in Task 9.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: grounded answers with citations and refusal`

### Task 7: Agent tools and memory

**Files:** Create `agent.py`; Test `tests/test_agent.py`

**Interfaces:**
- Consumes: `answer`, `Retriever`, `LLM`.
- Produces: `Agent(retriever, llm, max_turns_memory=6)`, with:
  - `chat(session_id: str, message: str) -> Answer`
  - tools `search_playbooks(query)`, `find_lesson(topic) -> list[str]` (heading paths), and `quiz_me(topic, n=3) -> str`

- [ ] **Step 1: Write the failing tests:**
  - `test_follow_up_uses_memory`: after "what is overfitting?", the follow-up "how do I prevent it?" makes the retriever receive a query containing "overfitting". The agent rewrites follow-ups into standalone queries using the last turns.
  - `test_quiz_tool_routes_on_quiz_intent`: "quiz me on cleaning" calls `quiz_me` once.
  - `test_memory_is_per_session_and_capped`
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Intent routing is a single cheap LLM call that returns JSON `{"tool": ..., "query": ...}`, with a fallback to `search_playbooks` when the JSON is invalid. Memory is a dict of deques in the process.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: agent with query rewriting, tools and session memory`

### Task 8: FastAPI service

**Files:** Create `api.py`; Test `tests/test_api.py`

**Interfaces:**
- Consumes: `Agent`.
- Produces:
  - `GET /health -> {"status":"ok","chunks":int}`
  - `POST /ask {"session_id": str, "question": str} -> {"answer": str, "citations": [...], "refused": bool}`
  - `create_app(agent: Agent) -> FastAPI` (dependency injection, so tests can use fakes)

- [ ] **Step 1: Write the failing tests** (TestClient with FakeLLM and FakeEmbedder):
  - `test_health`
  - `test_ask_returns_answer_and_citations`
  - `test_ask_rejects_empty_and_oversized`: 422 for an empty question and for one of 2,001 characters.
  - `test_api_returns_503_on_llm_error`: the message is "The AI service is busy. Please try again in a minute."
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Use Pydantic with `constr(min_length=1, max_length=2000)`. The CORS origin comes from env `ALLOWED_ORIGIN` (the LMS domain).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: FastAPI ask/health endpoints`

### Task 9: Evaluation harness

**Files:** Create `eval/questions.jsonl` (50 items) and `eval/run_eval.py`; Test `tests/test_eval.py`

**Interfaces:**
- Produces:
  - `hit_at_k(results: list[list[str]], gold: list[list[str]], k: int) -> float`
  - `faithfulness(answers, contexts, judge_llm) -> float`
  - CLI `python eval/run_eval.py --index index/ --out eval/report.json`
- Each item has the shape `{"id","question","gold_headings":[...],"tag":"core|informal|out_of_scope"}`. That means 40 core, 5 informal (Pidgin or casual phrasing) and 5 out-of-scope items.

- [ ] **Step 1: Write the failing tests:**
  - `test_hit_at_k`: hand-made lists give 2/3.
  - `test_out_of_scope_items_count_as_correct_when_refused`
  - `test_report_breaks_down_by_tag`
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** The judge prompt scores each claim in the answer as supported or unsupported by the cited chunks and returns a fraction. The report shows hit@1, hit@5, faithfulness, refusal accuracy, and p50/p95 latency, for both the overall set and each tag.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Write the 50 questions** from the playbook headings (the user reviews them).
- [ ] **Step 6: Commit** `feat: evaluation harness and 50-question set`

### Task 10: pgvector store on Supabase and comparison

**Files:** Create `pgstore.py`, `sql/001_chunks.sql`; Test `tests/test_pgstore.py` (skipped unless `DATABASE_URL` is set)

**Interfaces:**
- Produces: `PgVectorStore(dsn, dim)` with the same `add`/`search` signatures as `NumpyVectorStore`.
- Schema: `chunks(id text primary key, source text, heading text, text text, embedding vector(<dim>))`, with an HNSW index on cosine distance.
- Use a **new Supabase project**, separate from the LMS database.

- [ ] **Step 1:** Write the test `test_pg_matches_numpy_top1` (skipped without a DSN): on the fixture index, both stores return the same top-1 for 5 queries.
- [ ] **Step 2: Implement** with psycopg and `pgvector.psycopg.register_vector`.
- [ ] **Step 3:** Add a `--store numpy|pg` flag to the evaluation, and a latency comparison table to the report.
- [ ] **Step 4: Commit** `feat: pgvector store and store comparison`

### Task 11: Colab notebooks

**Files:** Create `notebooks/01_build_index.ipynb` and `notebooks/02_evaluate.ipynb`

- [ ] **Step 1:** Notebook 01: clone the repo → `pip install -e .` → keys from `userdata` → upload or mount the playbook files → `build-index` → download `index/`.
- [ ] **Step 2:** Notebook 02: load the index → run the evaluation → show the report table and a chart of hit@5 by tag → ask 3 demo questions.
- [ ] **Step 3: Verify** both notebooks are valid JSON (`python -m json.tool`) and that their cells run top-to-bottom on a clean kernel in Colab (the user clicks Run all and pastes back the output).
- [ ] **Step 4: Commit** `docs: Colab notebooks for indexing and evaluation`

### Task 12: Docker, CI and deployment

**Files:** Create `Dockerfile` and `.github/workflows/ci.yml`

- [ ] **Step 1:** Dockerfile: `python:3.11-slim`, install the package, copy `index/`, run `uvicorn playbook_assistant.api:app --host 0.0.0.0 --port 7860` (port 7860 for Hugging Face Spaces).
- [ ] **Step 2:** CI on push: ruff lint → `pytest` (offline) → `docker build` → run the container and `curl /health`, which must return 200.
- [ ] **Step 3:** **Pause for the user's OK.** Create the public GitHub repo `dammy-50/deenexus-playbook-assistant`, push, and confirm CI is green.
- [ ] **Step 4:** **Pause for the user's OK.** Deploy to Hugging Face Spaces (Docker) with secrets set in the Space settings.
- [ ] **Step 5: Commit** `ci: lint, test and docker smoke test`

### Task 13: README case study and LMS hook

**Files:** Write `README.md`; the LMS change goes in a separate branch and PR in `deenexus-lms`, following AGENTS.md.

- [ ] **Step 1:** The README follows the case-study template (TL;DR with metric tiles, context, data, architecture diagram, decisions and rejected alternatives, results table, a failure case, limitations, how to run). It credits Data Thinkers ("vector store from scratch" pattern).
- [ ] **Step 2:** Run the README through the `agentic-humanizer` and `humanizer-plus` skills.
- [ ] **Step 3 (optional):** A chat widget on the LMS lesson page calls `/ask`. This goes on its own branch and PR, never straight to master.
- [ ] **Step 4:** Update the CV `main.tex` Project A line with the real metrics.
