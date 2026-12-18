"""Generation benchmarks: TTFT, tokens/sec, prompt size, with/without compression."""
import json, statistics, time
import requests
from rag_chain import EdgeTourRAG, SYSTEM_PROMPT, MODEL, route
from compressor import compress

URL = "http://localhost:11434/api/chat"
QUESTIONS = [
    "Where is the best place to watch the sunrise in Jeju?",
    "Is the Hallasan trail closed?",
    "Is there a typhoon warning?",
]

def run_once(context, question):
    start = time.perf_counter(); ttft = None; tokens = 0; text = ""
    with requests.post(URL, json={"model": MODEL, "stream": True,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        "options": {"temperature": 0.2}}, stream=True, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line: continue
            chunk = json.loads(line)
            piece = chunk.get("message", {}).get("content", "")
            if piece and ttft is None: ttft = time.perf_counter() - start
            text += piece
            if chunk.get("done"): tokens = chunk.get("eval_count", 0)
    total = time.perf_counter() - start
    return ttft, total, tokens, text.strip()

if __name__ == "__main__":
    rag = EdgeTourRAG()
    # warm up both models so load time does not pollute the numbers
    rag.answer(QUESTIONS[0])
    for label, use_compression in [("no compression", False), ("compressed", True)]:
        ttfts, totals, rates = [], [], []
        print(f"\n=== {label} ===")
        for q in QUESTIONS:
            results = rag.retriever.search(q, top_n=3, where=route(q))
            context = "\n".join(f"[{i}] {d.metadata['name']}: {d.page_content}" for i, (d, _) in enumerate(results, 1))
            if use_compression:
                t0 = time.perf_counter()
                context = compress(context, q)
                print(f"  (compression took {time.perf_counter() - t0:.2f}s)")
            ttft, total, tokens, answer = run_once(context, q)
            rate = tokens / total if total else 0
            ttfts.append(ttft); totals.append(total); rates.append(rate)
            print(f"{q}\n  TTFT {ttft:.2f}s | total {total:.2f}s | {tokens} tok | {rate:.1f} tok/s | context {len(context)} chars\n  A: {answer[:120]}")
        print(f"MEDIAN {label}: TTFT {statistics.median(ttfts):.2f}s | total {statistics.median(totals):.2f}s | {statistics.median(rates):.1f} tok/s")