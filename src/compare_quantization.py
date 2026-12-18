"""Compare Llama 3.2 1B at 8-bit (Q8_0) vs 4-bit (Q4_K_M).

Same retrieval, same LLMLingua-2 compression, same questions.
Only the model quantization changes. Measures answer quality
(printed for manual check), time to first token and total time.
"""
import json, statistics, time

import requests

from compressor import compress
from rag_chain import EdgeTourRAG, SYSTEM_PROMPT, route

URL = "http://localhost:11434/api/chat"
MODELS = ["llama3.2:1b", "llama3.2:1b-instruct-q4_K_M"]
QUESTIONS = [
    "Where is the best place to watch the sunrise in Jeju?",
    "Is the Hallasan trail closed?",
    "Is there a typhoon warning?",
    "What is the capital of France?",
]


def run_once(model, context, question):
    start = time.perf_counter(); ttft = None; text = ""
    with requests.post(URL, json={"model": model, "stream": True,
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
    return ttft, time.perf_counter() - start, text.strip()


if __name__ == "__main__":
    rag = EdgeTourRAG()
    # build compressed contexts once, reuse for both models (fair test)
    contexts = {}
    for q in QUESTIONS:
        results = rag.retriever.search(q, top_n=3, where=route(q))
        context = "\n".join(
            f"[{i}] {d.metadata['name']}: {d.page_content}"
            for i, (d, _) in enumerate(results, 1))
        contexts[q] = compress(context, q)

    for model in MODELS:
        # warm up this model so load time does not pollute numbers
        run_once(model, contexts[QUESTIONS[0]], QUESTIONS[0])
        ttfts, totals = [], []
        print(f"\n===== {model} =====")
        for q in QUESTIONS:
            ttft, total, answer = run_once(model, contexts[q], q)
            ttfts.append(ttft); totals.append(total)
            print(f"{q}\n  TTFT {ttft:.2f}s | total {total:.2f}s\n  A: {answer}")
        print(f"MEDIAN {model}: TTFT {statistics.median(ttfts):.2f}s | "
              f"total {statistics.median(totals):.2f}s")