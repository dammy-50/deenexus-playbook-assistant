# DeeNexus Playbook Assistant

**A study helper that answers students' questions from their own course books, and shows which part of the book each answer came from.**

DeeNexus Academy teaches data analytics, machine learning and everyday AI. Its students get course books called playbooks. With this assistant, a student types a question and gets a short answer in seconds, without searching through pages. If the books don't cover the question, it says so.

**See it answer:** [the demo page](https://dammy-50.github.io/deenexus-playbook-assistant/) shows 16 real answers from my 50-question test, with their sources and both of its misses. The answers are saved, so the page doesn't take new questions.

**See the results:** the test scores, a chart and real answers are also saved in the second notebook, so you can read them without running anything.

| Notebook | Open |
|---|---|
| 1. Turn the books into a searchable index | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dammy-50/deenexus-playbook-assistant/blob/main/notebooks/01_build_index.ipynb) |
| 2. Test it with 50 questions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dammy-50/deenexus-playbook-assistant/blob/main/notebooks/02_evaluate.ipynb) |

Running them yourself needs a free Gemini key and the DeeNexus playbook files, which are not in this repository.

## An example

A student asks: *"abeg how I go clean my data before I start?"* (Pidgin for "please, how do I clean my data before I start?")

The assistant finds the "Clean the data" section and answers, in part:

> 1. **Find the problems first, then fix one thing at a time [1, 2].**
> 2. **Ask, do not guess:** if a quantity or value is blank, find the real number rather than making one up [1, 2].

The numbers in brackets point to the parts of the book it used, so the student can open them and check.

Ask it *"Who won the 2018 FIFA World Cup?"* and it replies: "I couldn't find that in the DeeNexus playbooks."

## Why not just use ChatGPT?

General chatbots answer from everything they have ever read. That can confuse a beginner, because the answer may use a different method from the one taught in class, and it can also be made up. This assistant is told to use only the DeeNexus books and to show its source.

## How it works, step by step

It works like an open-book exam:

1. **Cut the books into short passages,** each labelled with its chapter heading.
2. **Turn each passage into a list of numbers that stands for its meaning.** Passages about similar things get similar numbers.
3. **Do the same to the student's question,** then find the five passages closest to it in meaning. The words don't have to match.
4. **Give those passages to an AI model** (Google's Gemini) and ask it to answer from them alone, with a number beside each claim.
5. **If nothing in the books is close enough,** say so.

Engineers call this *retrieval-augmented generation*, or RAG: look it up first, then write the answer.

## Does it work?

I wrote 50 test questions: 40 ordinary ones, 5 in Pidgin or casual English, and 5 that have nothing to do with the course.

| What I checked | Result |
|---|---|
| Was the right part of the book among the five passages it found? | 43 of 45 questions |
| Was the right part the very first passage? | 39 of 45 |
| Did it refuse the questions that aren't in the books? | 5 of 5 |
| Was everything it said backed up by the book? | Fully in 44 of 45 answers, and half in the other one |
| How long did a typical answer take? | 2.2 seconds |

### Where it went wrong

Both misses came from the five Pidgin and casual questions. One was *"wetin be the rules wey I no suppose break for ML?"* ("what are the rules I must not break in machine learning?"). The book has a section called "Three rules you never break", but the assistant missed it and gave weak advice about following the steps in order. It is also the one answer that was only half backed up by the book. With 2 of 5 missed, students who write this way get a worse service, and that is what I plan to work on next.

### What it cannot do

- It knows only the DeeNexus playbooks.
- 50 questions is a small test. One question moves a score by about 2 points.
- Another AI model checks whether answers are backed up by the book, and it can make mistakes, so treat that score as a guide and not as proof.
- It forgets a conversation when the server restarts.

---

# For developers

Built by Abdulazeez Sodiq Adedamola (DeeNexus) with Python, Gemini, FastAPI, pgvector, Docker and GitHub Actions.

## Technical design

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

## Measured results

`python eval/run_eval.py --check-gold` confirms that every gold heading exists in the real index, and every evaluation run checks this first.

| Setup | hit@1 | hit@5 | Faithfulness | Refusal accuracy |
|---|---|---|---|---|
| Lexical baseline (hashed bag of words, offline) | 0.16 | 0.42 | n/a | n/a |
| Gemini embeddings + NumPy store | 0.87 | 0.96 | 0.99 | 1.00 |
| Gemini embeddings + pgvector | not run yet | not run yet | not run yet | not run yet |

Faithfulness is the share of claims in an answer that the cited passages support, scored by a separate model call that acts as judge. The Gemini free tier allows 20 judge calls a day, so grading the 45 answers took several days.

The AI for Everyday Work guide exists only as a PDF, so its chunks are whole pages rather than sections. Conversation memory is capped at 1,000 sessions. Session IDs must be random, such as a UUID, and each client address gets 20 questions a minute.

## Run it

Colab is the easiest route, with no local setup:

1. `notebooks/01_build_index.ipynb`: upload the playbooks and build the index.
2. `notebooks/02_evaluate.ipynb`: run the evaluation, view the results and try questions.

Locally:

```bash
pip install -e ".[gemini,serve,dev]"
pytest                                   # 81 tests, offline, no API keys needed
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
