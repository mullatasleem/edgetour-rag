"""Compression sweep: no compression vs LLMLingua-2 rate 0.7 vs 0.5.

Same retrieval, same model, same prompt. Only the compression rate
changes. Measures time to first token, total time, and clean
abstentions on 10 out-of-scope questions, plus 4 factual demo
questions printed for eyeball checking.
"""
import json
import statistics
import sys
import time
sys.stdout.reconfigure(encoding="utf-8")

import requests

from hybrid_search import HybridSearch
from compressor import compress
from rag_chain import MODEL, SYSTEM_PROMPT, OLLAMA_CHAT_URL, route
from test_abstention import QUESTIONS as ABSTENTION_QUESTIONS

DEMO_QUESTIONS = [
    "What is the best place to watch the sunrise in Jeju?",
    "Is the Hallasan trail closed?",
    "Is there a typhoon warning in Jeju?",
    "What is the capital of France?",
]

RATES = [None, 0.7, 0.5]  # None = no compression
ABSTAIN = "I don't have that information"


def build_context(hybrid, question):
    docs = hybrid.search(question, top_n=3, where=route(question))
    return "\n\n".join(doc.page_content for doc, _ in docs)


def run_once(context, question):
    payload = {
        "model": MODEL,
        "stream": True,
        "options": {"temperature": 0.2},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    start = time.time()
    ttft = None
    parts = []
    with requests.post(OLLAMA_CHAT_URL, json=payload, stream=True,
                       timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            if token and ttft is None:
                ttft = time.time() - start
            parts.append(token)
            if chunk.get("done"):
                break
    return ttft or 0.0, time.time() - start, "".join(parts).strip()


def main():
    hybrid = HybridSearch()

    # Warm up model + compressor so first timings are not cold loads.
    warm_ctx = build_context(hybrid, DEMO_QUESTIONS[0])
    compress(warm_ctx, question=DEMO_QUESTIONS[0], rate=0.7)
    run_once(warm_ctx, DEMO_QUESTIONS[0])

    questions = DEMO_QUESTIONS + ABSTENTION_QUESTIONS
    contexts = {q: build_context(hybrid, q) for q in questions}

    for rate in RATES:
        label = "none" if rate is None else str(rate)
        ttfts, totals = [], []
        abstained = 0
        print(f"\n=== compression rate: {label} ===")
        for q in questions:
            ctx = contexts[q]
            if rate is not None:
                ctx = compress(ctx, question=q, rate=rate)
            ttft, total, answer = run_once(ctx, q)
            ttfts.append(ttft)
            totals.append(total)
            if q in ABSTENTION_QUESTIONS and ABSTAIN in answer:
                abstained += 1
            if q in DEMO_QUESTIONS:
                print(f"Q: {q}\nA: {answer[:160]}")
        print(f"rate {label}: median TTFT {statistics.median(ttfts):.2f}s, "
              f"median total {statistics.median(totals):.2f}s, "
              f"clean abstentions {abstained}/10")


if __name__ == "__main__":
    main()
