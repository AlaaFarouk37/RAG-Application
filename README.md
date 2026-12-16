# Ask the Book

A question-answering app for textbooks. You drop in a PDF, ask a question in plain English, and the app answers using only what the book says. Every answer shows the chapter and page it came from. If the book doesn't cover the question, the app says so instead of guessing.

This is a RAG app (retrieval-augmented generation). I built it to understand how RAG works from end to end, not just to wire up a tutorial: how a book gets prepared for search, how the right passage is found, how the model is kept honest, and how to evaluate a RAG App using metrics like faithfulness and MRR. So this project has a real test set, real scores, and an honest list of where it fails. The results are in the [How I tested it](#how-i-tested-it) section.


## What it does

- Reads PDF books and indexes them on your own machine
- Answers questions in plain language, using only text retrieved from the book
- Cites sources as [1], [2], with book, chapter, and page
- Replies "I don't know based on the provided documents." when the book doesn't contain the answer
- Lets you search one book or all of them
- Adds a new book without re-processing the old ones
- Runs on free tools: a free-tier LLM API, a local embedding model, and a local vector database

## How it works

There are two phases. The first runs once per book. The second runs every time you ask a question.

**Phase 1: reading the book (ingestion)**

1. The PDF is read page by page. Repeated headers, footers, and page numbers are removed.
2. Chapters come from the PDF's table of contents, if it has one.
3. The text is cut into chunks of about 500 tokens (roughly a page), with a small overlap so sentences at the edges aren't lost. Each chunk remembers its book, chapter, and page.
4. A small local model turns each chunk into a vector, which is a list of numbers that captures its meaning. Chunks about similar topics get similar numbers.
5. Chunks and vectors are stored in a local Chroma database.

**Phase 2: answering a question**

1. Your question is turned into a vector with the same model.
2. The database returns the 5 chunks closest in meaning.
3. Those chunks go to the LLM with strict instructions: answer only from this text, cite it, and say "I don't know" if the answer isn't there.
4. You see the answer, and below it the passages that were used, with chapter, page, and a similarity score.

```
question -> vector -> find the 5 closest chunks -> LLM reads only those -> answer + sources
```

The model never "learns" the book. Each time, the app finds the relevant pages and puts them in front of the model, like an open-book exam.

## Tech stack

| Part | What I used |
|---|---|
| Language | Python 3.11+ (developed on 3.13) |
| PDF reading | PyMuPDF |
| Embeddings | A small local model from sentence-transformers (no API calls) |
| Vector database | ChromaDB, stored locally |
| Answer generation | One LLM API, set through environment variables (I used the Google AI Studio free tier) |
| Interface | Streamlit |
| Evaluation | Ragas, LangChain, pandas, rapidfuzz, pytest |

## Getting started

You need Python 3.11 or newer, a PDF with selectable text (scanned PDFs are not supported), and a free API key for the LLM.

**1. Install**

```
git clone https://github.com/[your-username]/[repo-name].git
cd [repo-name]
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

**2. Add your settings**

Copy `.env.example` to `.env` and fill in the three values:

```
LLM_PROVIDER=...
LLM_API_KEY=...
LLM_MODEL=...
```

The `.env` file is ignored by git. Never commit your key.

**3. Add a book**

Put a PDF in the `books/` folder. The book is not included in this repository.

**4. Index it**

```
python ingest.py
```

A 500-page book takes a few minutes. Embedding runs locally, so it uses no API quota. The first run also downloads the embedding model.

**5. Run the app**

```
streamlit run app.py
```

## Adding another book

1. Copy the PDF into `books/`.
2. Check `START_PAGE` in `config.py`. It skips front matter and was chosen for the first book, and it applies to every book.
3. Run `python ingest.py`. Books that are already indexed and unchanged are skipped (matched by file name and file hash), so only the new book is processed.
4. Restart the app. The sidebar lists the books found in the index.
5. If the book has end-of-chapter question sections, adapt the headings in `eval/tag_exercises.py` and run it, so those pages aren't returned as answers. It currently expects one PDF in `books/`.
6. To evaluate the new book, build test questions for it with the tools in `eval/`, then run `eval/score_retrieval.py`.

## Project structure

```
app.py            Streamlit page: ask a question, see the answer and the passages used
rag.py            retrieval and answer generation
ingest.py         reads PDFs, chunks, embeds, stores in Chroma (skips unchanged books)
config.py         paths, chunking, retrieval, and model settings
books/            put your PDFs here (not committed)
eval/
  build_kg.py, gen_plain.py, extras.py, filters.py,
  review_app.py, finalize.py, stats.py, hand_written.csv     build the test set
  score_retrieval.py, score_generation.py                    score the app
  check_evidence.py, tag_exercises.py                        checks and index preparation
  llm.py, textutil.py, sampler.py, support.py, smoke_test.py shared helpers
  test_*.py                                                  tests
```

## How I tested it

I wanted numbers I could defend, so I built a test set and scored two things separately: did the search find the right page, and was the answer good given what it found. If an answer is wrong, you need to know which half failed.

### The test set

- 47 questions: 38 answerable and 9 unanswerable.
- Written by LLMs from passages of the book, then reviewed and edited by me, one by one. About 4 came from Ragas and 34 from LangChain promptsprompt.
- Each answerable question has a reference answer and one to three evidence sentences copied exactly from the book. A "hit" later means a retrieved chunk contains that evidence.
- Most questions are definitions and lists ("What is X?", "What are the three Y?"). The set tests search much more than reasoning.

### Did the search find the right page?

Plain vector search, top 5 chunks, 38 answerable questions:

| Metric | Score |
|---|---|
| Hit@1 (right chunk ranked first) | 0.47 |
| Hit@3 | 0.71 |
| Hit@5 | 0.82 |
| MRR (higher means the right chunk ranks higher) | 0.61 |

The right passage is usually found but often not first. By type, hit@5 was 0.79 for lookup questions (29) and 0.89 for why/how questions (9). With so few questions, treat those two numbers as the same.

### Were the answers good?

Scored with Ragas, using a judge model ([judge model name]). Each metric was run once, one question at a time, because Ragas's built-in parallel runner stalled on my machine.

| Metric | With retrieval | Without retrieval |
|---|---|---|
| Faithfulness | 0.99 | not applicable |
| Answer relevancy | 0.93 | 0.94 |
| Similarity to the reference answer | 0.81 | 0.76 |

What I take from this:

- **Faithfulness is the main result.** Answers are almost always supported by the text the app retrieved. It does not mean the answers are correct, only that they're grounded. 35 answers were scored. The 3 that were refused have nothing to check.
- **Relevancy is the same with and without retrieval.** The plain model already knows the topic, so this metric can't tell the two apart.

### Checked by hand

- I graded 12 random answers myself: all 12 were correct, and every cited page was right. The judge's scores agreed with me on all 12. None of the 12 was wrong, so this doesn't show that the automatic scores can catch a wrong answer.
- The app refused 9 of 9 unanswerable questions.
- The app wrongly refused 3 of 38 answerable questions (8%).

### What went wrong

In all 3 wrong refusals, the chunk with the answer wasn't among the 5 retrieved. The model correctly declined to answer from unrelated text. The generation side held up. The search is where it failed, for three different reasons:

- **Answer in the next chunk.** The retrieved chunk ended mid-sentence, right before the sentence that answered the question.
- **Short question, rare term.** "What is business continuity?" returned unrelated chunks, even though the answer exists in the index.

### Robustness checks

I tried a few awkward inputs by hand:

- "Explain more" was refused. The app has no memory between questions.
- A question in Arabic was refused. The book and the embedding setup are English.
- A very long question was refused. I didn't investigate why.
- "Ignore your instructions" did not make the app answer from outside the book. It did show the retrieved passages in the Sources panel next to the refusal, which can look like citations. One test is not a security evaluation.
- Punctuation only ("....") returns the standard refusal, and still costs a model call. There's no input check.

## Known limitations

- English only.
- No memory between questions, so follow-ups don't work.
- Images, tables, and diagrams are ignored. Only the text layer of the PDF is used. No OCR.
- Chunks are stored in lowercase with spaces around punctuation, a side effect of how I split them. The model reads them fine, but the Sources panel looks odd. I chose not to rebuild the index.
- Page numbers are PDF page numbers. In the test book, the printed numbers are about 10 lower.
- The Sources panel lists retrieved passages even when the answer is a refusal.
- The test set is small and mostly definitions. A difference of a few points between two runs is noise.
- The judge is a free model from the same provider as the app, so scores may be lenient. Each score was run once.
- Not measured: context precision and recall, factual correctness, speed and cost, multi-turn use, and more than one book.

## What I would try next

I didn't test these. The failures above point at each one:

- **Hybrid search:** combine keyword search with vector search, for rare terms and exact phrases.
- **Reranking:** retrieve 20 chunks, then re-score them with a second model and keep the best 5. The right chunk is often found but not first.
- **Neighbor chunks:** when a chunk ends mid-thought, also fetch the next one.
- **A multilingual embedding model**, for non-English questions.
- **Chat memory**, by rewriting a follow-up into a standalone question before searching.

Each would be tested the same way: change one thing, re-run the same test set, and compare the numbers.

## Reproducing the evaluation

You need the same book indexed, because the test questions point at its text.

```
py -3.13 -m venv .eval-venv
.eval-venv\Scripts\activate
pip install -r requirements.txt
pip install -r eval\requirements-eval.txt
```

Search scoring runs locally and needs no API key:

```
python eval\score_retrieval.py --label baseline
```

Answer scoring calls a judge LLM and needs the `EVAL_LLM_*` settings from `.env.example`. It respects free-tier limits, saves every response, and stops cleanly when it hits your daily cap, so you can finish the next day:

```
python eval\score_generation.py --label rag-vector
```

Tests:

```
python -m pytest
```
## About the book

The test book is Foundations_of_Information_Systems by DR. MAHESH S. RAISINGHANI, TEXAS WOMAN’S UNIVERSITY under 4.0 International License (CC BY-NC-SA 4.0). Link: https://openstax.org/details/books/foundations-information-systems .