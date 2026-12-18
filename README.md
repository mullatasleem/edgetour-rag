\# EdgeTour-RAG



Edge-native retrieval-augmented generation for Jeju Island tourism and civic hazards. Hybrid retrieval finds the right facts, prompt compression shrinks them, a small local model answers from them only, and every speed claim is measured.



\## What it does

\- Tourism Q\&A over 729 real Jeju places (OpenStreetMap + Wikipedia), 451 with Korean names

\- Civic-hazard routing over 10 synthetic safety alerts (typhoon, trail closure, ferry cancellation, flooding, fog, rockfall). Synthetic on purpose: safety systems are tested with simulated alerts that fire on cue

\- Safety questions are routed to the hazard slice before ranking, so a beach can never outrank a typhoon alert

\- Answers are grounded: the model may use only retrieved context, and must say "I don't have that information" when the context does not contain the answer

\- Runs fully locally: Llama 3.2 1B through Ollama, no cloud generation, no API key

\- Mock webhook dispatch sends hazard alerts as JSON to a local receiver



\## How it works

Question -> router (hazard keywords -> hazard slice, else tourism) -> hybrid retrieval (Chroma semantic search with all-MiniLM-L6-v2 embeddings + BM25 keyword search, fused with Reciprocal Rank Fusion) -> LLMLingua-2 prompt compression (rate 0.7) -> Llama 3.2 1B via Ollama chat API -> grounded answer with sources, route and timings.



Why hybrid: semantic search understands meaning, but Chroma's approximate HNSW search can occasionally miss the true best match. This was observed live during development: a typhoon query once missed the typhoon alert in semantic-only search. BM25 matches exact words and never misses "typhoon". Together they cover each other's weakness, and metadata filters keep each query inside the right slice.



Why compression: on CPU, processing the prompt dominates waiting time. LLMLingua-2 (bert-base multilingual) removes low-value tokens from the retrieved context before generation, so the 1B model reads a shorter prompt.



\## Measured results

Retrieval latency, 10 queries x 20 repeats, warm-up excluded:

| Retriever | Median | p95 |

|---|---|---|

| BM25 keyword | 0.87 ms | 1.37 ms |

| Semantic (Chroma) | 13.89 ms | 16.58 ms |

| Hybrid (RRF) | 16.09 ms | 19.56 ms |



One-time load (embedding model + index + BM25): 6.68 s. Corpus: 739 documents, 744 chunks, 384-dimension embeddings.



Generation, 3 questions, medians, local CPU inference:

| Setting | Time to first token | Total answer time |

|---|---|---|

| No compression | 5.49 s | 7.58 s |

| LLMLingua-2 compressed | 2.21 s | 4.29 s |



Compression itself takes about 0.8 s per query and shrinks the context from about 730 to about 550 characters. Answers stayed correct with hazard details preserved (for example, trail closure reason and rainfall amount) in both settings.



\## Setup

```cmd

git clone https://github.com/mullatasleem/edgetour-rag.git

cd edgetour-rag

py -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

ollama pull llama3.2:1b

python src\\embed.py

python src\\build\_index.py

python src\\rag\_chain.py

streamlit run app.py







\## Honest limitations

\- Hazard alerts are synthetic test fixtures, not a live feed

\- Embeddings are English-focused; Korean queries lean on the BM25 side (multilingual embeddings are future work)

\- A 1B model can over-abstain; chat-format prompting, a softer abstention rule and top-3 context reduce this, verified on the demo questions

\- Generation takes seconds on CPU; this is the cost of fully local inference, and compression is measured against it

\- The router is keyword-based, so a question mixing tourism and safety is sent to one slice only

