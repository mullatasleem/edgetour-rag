# EdgeTour-RAG

**Can a 1B language model answer Jeju tourism and safety questions on a laptop, with no cloud, and say "I don't know" when it should?**

EdgeTour-RAG is an edge-native retrieval-augmented generation system for Jeju Island. Hybrid retrieval finds the right facts, prompt compression shrinks them, a small local model answers from them only, and every speed and reliability claim is measured.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Ollama](https://img.shields.io/badge/Ollama-Llama_3.2_1B-black)
![Streamlit](https://img.shields.io/badge/Streamlit-chat_app-red)
![Chroma](https://img.shields.io/badge/Chroma-vector_search-green)
![License](https://img.shields.io/badge/runs-100%25_local-orange)

## Key results

| Measurement | Result |
|---|---|
| Hybrid retrieval latency (median) | 16.09 ms |
| Time to first token with LLMLingua-2 compression | 2.21 s (from 5.49 s without) |
| Total answer time with compression | 4.29 s (from 7.58 s without) |
| Clean abstention, 8-bit vs 4-bit (10 out-of-scope questions) | 6/10 vs 3/10 |
| Model size, 8-bit vs 4-bit | 1.3 GB vs 807 MB |
| Total RAM, CPU only, no GPU | about 2.9 GB |
| 50-question evaluation, manually judged | 27 correct, 9 partly, 14 wrong |
| Retrieval quality, hybrid+filter (25 labelled questions) | Recall@3 1.00, MRR 1.000 |
| Korean retrieval, multilingual embeddings | Recall@3 0.50 (was 0.00) |

## What it does

- Tourism Q&A over 730 real Jeju places (OpenStreetMap + Wikipedia), 451 with Korean names
- Civic-hazard routing over 10 synthetic safety alerts (typhoon, trail closure, ferry cancellation, flooding, fog, rockfall). Synthetic on purpose: safety systems are tested with simulated alerts that fire on cue
- Safety questions are routed to the hazard slice before ranking, so hazard questions matching the router keywords search only the hazard collection
- Answers are grounded: the model may use only retrieved context, and must say "I don't have that information" when the context does not contain the answer
- Runs fully locally: Llama 3.2 1B through Ollama, no cloud generation, no API key
- Streamlit chat app showing route, sources and timings under every answer
- Mock webhook dispatch sends hazard alerts as JSON to a local receiver

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Router}
    R -->|hazard keywords| H[Hazard slice]
    R -->|otherwise| T[Tourism slice]
    H --> HR[Hybrid retrieval<br/>Chroma semantic + BM25 keyword<br/>Reciprocal Rank Fusion]
    T --> HR
    HR --> C[LLMLingua-2<br/>prompt compression]
    C --> M[Llama 3.2 1B<br/>via Ollama, local]
    M --> A[Grounded answer<br/>+ sources + timings]
```

Why hybrid: semantic search understands meaning, but Chroma's approximate HNSW search can occasionally miss the true best match. This was observed live during development: a typhoon query once missed the typhoon alert in semantic-only search. BM25 matches exact words and never misses "typhoon". Together they cover each other's weakness, and metadata filters keep each query inside the right slice.

Why compression: on CPU, processing the prompt dominates waiting time. LLMLingua-2 (bert-base multilingual) removes low-value tokens from the retrieved context before generation, so the 1B model reads a shorter prompt.

## Measured results

Retrieval latency, 10 queries x 20 repeats, warm-up excluded:

| Retriever | Median | p95 |
|---|---|---|
| BM25 keyword | 0.87 ms | 1.37 ms |
| Semantic (Chroma) | 13.89 ms | 16.58 ms |
| Hybrid (RRF) | 16.09 ms | 19.56 ms |

One-time load (embedding model + index + BM25): 6.68 s. Corpus: 730 tourism places plus 10 synthetic hazard alerts make 740 documents, split into 746 chunks, 384-dimension embeddings.

Generation, 3 questions, medians, local CPU inference:

| Setting | Time to first token | Total answer time |
|---|---|---|
| No compression | 5.49 s | 7.58 s |
| LLMLingua-2 compressed | 2.21 s | 4.29 s |

Retrieval quality, 25 labelled questions (15 tourism, 10 hazard), expected source in top 3 (Recall@3) and mean reciprocal rank (MRR), script in src/retrieval_quality.py:

| Retriever | Recall@3 | MRR |
|---|---|---|
| Semantic only (Chroma) | 0.96 | 0.920 |
| BM25 only | 1.00 | 0.973 |
| Hybrid (weighted RRF) | 1.00 | 1.000 |
| Hybrid + metadata filter (shipped) | 1.00 | 1.000 |

BM25 is strong on named places, so the keyword list carries double weight in fusion. Semantic-only search once dropped the typhoon alert to rank 3 after an index rebuild (approximate HNSW search variance); the metadata filter pulled it back to rank 1. This test also exposed a dataset gap: Bijarim Forest was missing from the corpus, which explained a source miss in evaluation. It was added as a curated entry and the index rebuilt.

Korean retrieval: with the original English-focused embeddings (all-MiniLM-L6-v2), semantic search scored Recall@3 0.00 on 10 Korean questions. Swapping to multilingual embeddings (paraphrase-multilingual-MiniLM-L12-v2, same 384 dimensions) raised Korean Recall@3 to 0.50 and MRR to 0.450, with all three Korean hazard questions ranking first (src/multilingual_embeddings.py). English retrieval stayed at Recall@3 1.00 after BM25-weighted fusion. The multilingual model is larger, about 471 MB, which is the measured cost of Korean support.

Compression sweep, 13 unique questions (3 factual, 10 out-of-scope), same retrieval and model, only the LLMLingua-2 rate changes, run twice (src/compression_sweep.py):

| Rate | Median time to first token, run 1 / run 2 | Clean abstentions, run 1 / run 2 |
|---|---|---|
| No compression | 4.79 s / 10.49 s | 6/10 / 5/10 |
| 0.7 (shipped) | 4.22 s / 7.94 s | 4/10 / 2/10 |
| 0.5 | 3.76 s / 6.31 s | 4/10 / 5/10 |

The speed ordering is stable across runs: stronger compression is faster, and factual demo answers stayed correct at every rate. Absolute times and abstention counts vary run to run at this sample size, and abstention does not improve with compression. That instability is itself part of the reliability picture at 1B. The system ships rate 0.7 as the balance point.

Compression itself takes about 0.8 s per query and shrinks the context from about 730 to about 550 characters. Answers stayed correct with hazard details preserved (for example, trail closure reason and rainfall amount) in both settings.

Quantization comparison, same retrieval and compression, only the model changes. Speed from the 4 demo questions; abstention from 10 out-of-scope questions:

| Model | Size | Median time to first token | Median total | Clean abstentions |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0 (8-bit) | 1.3 GB | 5.33 s | 6.46 s | 6/10 |
| Llama 3.2 1B Q4_K_M (4-bit) | 807 MB | 3.90 s | 5.52 s | 3/10 |

Finding: 4-bit is about 38% smaller and faster, and factual Jeju answers stayed grounded in these tests, but abstention reliability dropped from 6/10 to 3/10, with garbled outputs appearing only at 4-bit. Abstention is imperfect at both settings; 8-bit failures mostly answered general knowledge correctly from memory. For safety-critical answers, this project ships the 8-bit model and reports the trade-off as measured. Scripts: src/compare_quantization.py and src/test_abstention.py.

Two more measured checks. Abstention scored 6/10 at both temperature 0.2 and temperature 0, failing on the same questions, so the failures are systematic, not sampling luck (src/test_temperature.py). Memory footprint: about 1.4 GB RAM for the Python side (embeddings, index, compression) plus 1.5 GB for the loaded Ollama model, 100% CPU, no GPU (src/measure_memory.py).

## Evaluation

50 categorized questions (src/evaluate.py, results in eval_results.json): tourism 15, hazard 10, abstention 10, Korean 10, mixed tourism+safety 5.

Auto-checked source-hit after the router fix below: tourism 14/15, hazard 10/10, clean abstention 6/10. Manual judging of answer text (correct / partly / wrong): tourism 11/4/0, hazard 7/3/0, abstention 6/0/4, Korean 1/1/8, mixed 2/1/2. Overall 27 correct, 9 partly, 14 wrong. English tourism and hazard answers are strong; Korean generation is the weak spot (see limitations).

Citation faithfulness, scored separately on 26 Dec 2026: of the 40 answers that cited a source (10 abstentions scored separately), 17 were fully supported by their cited source, 11 partly supported, and 12 not supported. Hazard answers are mostly fully supported because alerts are short and exact; partly-supported tourism answers come from thin one-line sources where the model fills gaps with generic claims. Scoring method: each non-abstaining answer was judged manually against the text of its cited sources. Fully supported means every claim appears in a cited source; partly supported means the main claim is supported but a detail is invented or garbled; not supported means the main claim is absent from or contradicted by the cited sources. Individual judgments for all 50 questions are in `citation_faithfulness_eval.csv`.

The first evaluation run found a safety bug: router keywords missed "advisory" and "safe", so strong-wind and flash-flood questions were routed to tourism and answered with false reassurance. Adding advisory/safe/safety and Korean hazard keywords fixed all three cases on re-evaluation (before: eval_results_v1.json, after: eval_results.json). Evaluation found the bug; measurement proved the fix.

Error analysis from manual judging (27 correct, 9 partly, 14 wrong):

- **Korean is the main weakness** (1 correct, 1 partly, 8 wrong of 10). Two causes, measured separately: Korean retrieval was 0.00 with English-focused embeddings, fixed to 0.50 with multilingual embeddings, and Korean generation at 1B is still weak and sometimes garbled.
- **Abstention fails on memorized facts** (6 of 10 clean). Questions like the chemical symbol for water were answered correctly from model memory instead of abstaining. The answers were true, but they broke the grounding rule, which is the failure that matters for safety use.
- **Detail hallucination with correct retrieval.** Some tourism answers named the right place but invented a detail, such as a wrong location. Source-hit is not the same as a faithful answer, which is why answers were judged by hand.
- **Mixed tourism-plus-safety questions** (2 correct, 1 partly, 2 wrong) expose the keyword router: a question is sent to one slice only, so the other half can be missed or over-abstained.
- **Dataset gaps look like retrieval failures.** Bijarim Forest was absent from the corpus; no retriever can find a document that does not exist. Evaluation found it, the corpus was fixed, and retrieval was re-measured.

## Setup

```cmd
git clone https://github.com/mullatasleem/edgetour-rag.git
cd edgetour-rag
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2:1b
python src\embed.py
python src\build_index.py
python src\rag_chain.py
streamlit run app.py
```

## Honest limitations

- Hazard alerts are synthetic test fixtures, not a live feed
- Korean retrieval improved with multilingual embeddings (Recall@3 0.50), but Korean generation at 1B is still weak and sometimes garbled
- A 1B model can over-abstain and under-abstain; chat-format prompting, a softer abstention rule and top-3 context reduce this, verified on the evaluation questions, but abstention is measured at 6/10, not solved
- Generation takes seconds on CPU; this is the cost of fully local inference, and compression is measured against it
- Citation faithfulness is limited: only 17 of 40 citing answers were fully supported by their cited source, so retrieval finding the right document does not guarantee a grounded answer
- The router is keyword-based, so a question mixing tourism and safety is sent to one slice only; mixed questions sometimes over-abstain

## Future work

- Larger categorized evaluation with manual answer judging
- Korean generation improvement for 1B on-device models
- Abstention improvement methods, measured against quantization and compression trade-offs. A first prompt experiment on 26 Dec 2026 is reported honestly: stricter abstention prompts reached 10/10 clean abstentions but refused real factual questions, while a minimal prompt change fell to 4/10, so no variant was shipped
- Mixed-intent routing beyond single-slice keywords
