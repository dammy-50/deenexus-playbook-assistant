# DeeNexus Playbook Assistant

A study assistant for DeeNexus Academy learners. Learners ask about data analytics, machine learning or everyday AI, and it answers from the DeeNexus course playbooks, citing the section behind each claim. When the playbooks don't cover a question, it says so.

| Retrieval hit@5 | Faithfulness | Off-topic refusals | Median latency |
|---|---|---|---|
| _pending Colab run_ | _pending_ | _pending_ | _pending_ |

Built by Abdulazeez Sodiq Adedamola (DeeNexus). Python, Gemini, FastAPI, pgvector, Docker, GitHub Actions.

## The problem

DeeNexus learners work through four playbooks: Machine Learning, two editions of the AI-Assisted Analyst's Playbook (Python and Excel), and AI for Everyday Work. Between live sessions they get stuck on questions the playbooks already answer ("which metric should I use?", "how do I clean this column?"), and finding the right page takes time. Many of them write in Pidgin or casual English, which keyword search handles badly.

I wanted an assistant that:

- answers only from DeeNexus material, so learners hear the method the course teaches;
- shows where each answer came from, so a learner can open the playbook and read more;
- refuses off-topic questions rather than inventing an answer;
- comes with an evaluation set, so I can tell whether a change helped.

## How it works

```mermaid
flowchart LR
  A[Playbook HTML and PDF] --> B[Heading-aware chunks]
  B --> C[Gemini embeddings]
  C --> D[(NumPy store, written from scratch)]
  C --> E[(pgvector on Supabase)]
  Q[Learner question] --> R[Router: pick a tool, rewrite follow-ups]
  R --> S[Retriever: top-k, drop near-duplicates]
  D --> S
  S --> T[Answer with numbered citations, or refuse]
  T --> API[FastAPI /ask]
```

1. **Ingestion.** I parse the playbooks from their HTML sources rather than the PDFs, so every chunk keeps its heading path, for example `Choose how you score, before you train > The accuracy trap`. Chunks hold about 1,200 characters with a 150-character overlap, and each starts with its heading path.
2. **Embeddings.** `gemini-embedding-001` at 768 dimensions, with separate document and query task types. Batches of 64 requests, with retries on 429 and 5xx errors.
3. **Two vector stores.** A cosine-similarity store written from scratch in NumPy (vectors normalised once, then a single matrix product and a partial sort), and pgvector with an HNSW index. Both hold the same embeddings, so the comparison is like for like.
4. **Retrieval.** The retriever over-fetches, then drops passages that are near-copies of ones already kept. The Python and Excel editions share most of their text (measured token overlap between 0.96 and 1.0), so without this step the top five results are often the same paragraph twice.
5. **Grounded answers.** I number the passages `[1]` to `[k]`. The model has to cite them, and to reply with a fixed refusal sentence when the answer isn't there. The code strips citations to passages that don't exist, and if no passage clears a similarity threshold it skips the answering call and returns the refusal.
6. **Agent.** One cheap routing call per message picks a tool (`search_playbooks`, `find_lesson` or `quiz_me`) and rewrites follow-ups such as "how do I prevent it?" into a standalone search query, using the last few turns of conversation memory.

## Decisions and the alternatives I rejected

| Decision | Rejected alternative | Why |
|---|---|---|
| Parse HTML sources | Parse the PDFs | PDF text loses the heading structure, and headings are what make citations useful to a learner. |
| Write the vector store myself, and also run pgvector | Use a vector database only | At about 120 chunks, a NumPy search takes well under a millisecond. Writing it myself shows the method, and pgvector shows the production path. The evaluation compares the two. |
| Deduplicate by token overlap of chunk bodies | Deduplicate by vector cosine | Token overlap works the same way for both stores, and it matched every real duplicate between the Python and Excel editions. |
| Refuse below a score threshold before the answering call | Always answer | Off-topic questions cost only the cheap routing call, and the model never sees weak context that it might stretch into an answer. |
| Gemini by default, with Claude as an option | A single provider | The Gemini free tier keeps running costs near zero. The model wrapper is one small interface, so switching provider is an environment variable. |

## Results

I wrote 50 evaluation questions from the playbook headings: 40 core questions, 5 informal or Pidgin ones (for example "abeg how I go clean my data before I start?") and 5 off-topic ones. `python eval/run_eval.py --check-gold` confirms that every gold heading exists in the real index, and every evaluation run checks this first.

| Setup | hit@1 | hit@5 | Faithfulness | Refusal accuracy |
|---|---|---|---|---|
| Lexical baseline (hashed bag of words, offline) | 0.16 | 0.42 | n/a | n/a |
| Gemini embeddings + NumPy store | _pending_ | _pending_ | _pending_ | _pending_ |
| Gemini embeddings + pgvector | _pending_ | _pending_ | _pending_ | _pending_ |

Faithfulness is the share of claims in an answer that the cited passages support, scored by a separate model call that acts as judge.

### A failure case

_To be filled after the Colab run: one question the assistant got wrong, why it went wrong, and what changed as a result._

### Limitations

- 50 questions is a small set: each question moves a score by 2 percentage points.
- The faithfulness judge is itself a language model and makes mistakes, so I spot-check its scores by hand.
- The AI for Everyday Work guide exists only as a PDF, so its chunks are whole pages rather than sections.
- Conversation memory lives in the server's memory (capped at 1,000 sessions) and is lost on restart. Session IDs must be random, such as a UUID, and each client address gets 20 questions a minute.

## Run it

Colab is the easiest route, with no local setup:

1. `notebooks/01_build_index.ipynb`: upload the playbooks and build the index.
2. `notebooks/02_evaluate.ipynb`: run the evaluation, view the results and try questions.

Locally:

```bash
pip install -e ".[gemini,serve,dev]"
pytest                                   # 51 tests, offline, no API keys needed
export GEMINI_API_KEY=...                # PowerShell: $env:GEMINI_API_KEY="..."
python -m playbook_assistant.cli build-index --out index
python eval/run_eval.py --index index
uvicorn --factory playbook_assistant.api:create_app_from_env --port 7860
```

```bash
curl -X POST localhost:7860/ask -H "Content-Type: application/json" \
  -d '{"session_id": "3f2b8c1e-5d4a-4e7b-9c1d-2a6f8e0b7c45", "question": "Why is accuracy misleading for fraud?"}'
```

Docker images are built and smoke-tested in GitHub Actions on every push.

## Credits

The idea of writing a vector store from scratch before using a managed one comes from the Data Thinkers YouTube series on retrieval-augmented generation. The code here is my own.
