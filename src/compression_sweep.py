"""Compression sweep, fixed counting (19 Dec 2026 correction).

Original sweep put "What is the capital of France?" in both the demo
list and the abstention list, so it ran twice and its clean abstention
was counted twice: reported 7/5/5 of 10 was really 6/4/4 unique.
This version runs 3 factual demo questions + 10 abstention questions,
13 unique questions, and counts each abstention question once.
Same retrieval, model, prompt and rates as the original.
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

    warm_ctx = build_context(hybrid, DEMO_QUESTIONS[0])
    compress(warm_ctx, question=DEMO_QUESTIONS[0], rate=0.7)
    run_once(warm_ctx, DEMO_QUESTIONS[0])

    # Tagged, unique questions: ("demo", q) x3 + ("abstention", q) x10.
    tagged = ([("demo", q) for q in DEMO_QUESTIONS]
              + [("abstention", q) for q in ABSTENTION_QUESTIONS])
    assert len({q for _, q in tagged}) == len(tagged), "duplicate question"
    contexts = {q: build_context(hybrid, q) for _, q in tagged}

    for rate in RATES:
        label = "none" if rate is None else str(rate)
        ttfts, totals = [], []
        abstained = 0
        print(f"\n=== compression rate: {label} ===")
        for kind, q in tagged:
            ctx = contexts[q]
            if rate is not None:
                ctx = compress(ctx, question=q, rate=rate)
            ttft, total, answer = run_once(ctx, q)
            ttfts.append(ttft)
            totals.append(total)
            if kind == "abstention" and ABSTAIN in answer:
                abstained += 1
            if kind == "demo":
                print(f"Q: {q}\nA: {answer[:160]}")
        print(f"rate {label}: median TTFT {statistics.median(ttfts):.2f}s, "
              f"median total {statistics.median(totals):.2f}s, "
              f"clean abstentions {abstained}/10 "
              f"(13 unique questions)")


if __name__ == "__main__":
    main()
