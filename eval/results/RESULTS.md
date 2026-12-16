# Evaluation Results

## Retrieval

Exact evidence-substring hit metrics from the saved baseline run (top 5; n counts answerable questions).

| Group | n | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| Overall | 38 | 0.474 | 0.711 | 0.816 | 0.605 |
| Explain | 9 | 0.556 | 0.667 | 0.889 | 0.667 |
| Lookup | 29 | 0.448 | 0.724 | 0.793 | 0.586 |
| Dev | 22 | 0.364 | 0.591 | 0.727 | 0.504 |
| Heldout | 16 | 0.625 | 0.875 | 0.938 | 0.745 |

## Generation

Means from saved Ragas results. `n` is the answerable item count in the group. RAG means exclude the three answerable items the app refused; baseline means include all items in the group.

| Group | n | RAG Faithfulness | RAG Answer Relevancy | RAG Semantic Similarity | No-retrieval Answer Relevancy | No-retrieval Semantic Similarity |
|---|---:|---:|---:|---:|---:|---:|
| Lookup | 29 | 0.987 | 0.932 | 0.820 | 0.953 | 0.765 |
| Explain | 9 | 1.000 | 0.907 | 0.790 | 0.915 | 0.750 |
| Dev | 22 | 0.992 | 0.946 | 0.792 | 0.953 | 0.749 |
| Heldout | 16 | 0.988 | 0.902 | 0.838 | 0.931 | 0.778 |

## Refusals

- Correctly refused: 9 of 9 unanswerable items.
- Unanswerable items not refused: none.
- Answerable items wrongly refused:
  - `plain-00030` — How do companies benefit from connecting different products to form a unified ecosystem? Evidence rank: no hit in top 5.
  - `plain-00040` — What are the three methods of data acquisition? Evidence rank: no hit in top 5.
  - `plain-00043` — What is business continuity? Evidence rank: no hit in top 5.

## Reproducibility

- Golden set: 47 non-empty lines; SHA-256 `f911b1b1550c78a4f853c4fde2811260981ec61d9c222169a5c6b85bc44392cc`.
- App model: `gemini-3.5-flash-lite`.
- Judge model: `gemini-3.5-flash-lite`; temperature 0.
- Pinned evaluation packages: Ragas 0.2.15, LangChain 0.3.27, sentence-transformers 6.3.0.
- Retrieval: `rag.retrieve()`, k=5, Chroma collection `book_chunks`, `is_exercise=False`; evidence hit requires an exact substring after `normalize()`. Similarity is `1 - distance`.
- Retrieval run timestamp from result filename: 2026-12-13 23:05:52 +02:00.
- Generation result files last updated: 2026-12-15 19:13:14 +02:00.
- Calls recorded: Stage 1 app answers, 32; pilot Faithfulness, 5; pilot ResponseRelevancy, 3; initial full generation run, 157 total. The initial result log does not preserve separate Stage 3 and Stage 4 call totals. Faithfulness repair/retry runs used 97 and 7 calls, respectively.
