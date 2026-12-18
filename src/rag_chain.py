"""Day 14: RAG chain — hybrid retrieval + local Llama 3.2 1B via Ollama.

Route the query (hazard keywords -> hazard slice, else tourism slice),
retrieve top chunks, compress the context with LLMLingua-2, generate
locally via the Ollama chat API. The model must answer only from
context and abstain when the context has no answer.
"""
import time

import requests

from compressor import compress
from hybrid_search import HybridSearch

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:1b"

HAZARD_KEYWORDS = [
    "typhoon", "warning", "alert", "advisory", "closed", "closure",
    "ferry", "cancelled", "canceled", "flood", "storm", "heat wave",
    "fog", "rockfall", "erosion", "danger", "hazard", "safe", "safety",
    "태풍", "경보", "폐쇄", "홍수", "안개", "폭염", "강풍", "낙석", "결항",
]

SYSTEM_PROMPT = """You are EdgeTour, a Jeju Island assistant. Answer the question using only the context the user provides. If the context mentions the topic of the question, answer in one or two short sentences and name the place or alert. Only if the context is about completely different topics, say exactly: I don't have that information. Never repeat the context back."""


def route(query):
    q = query.lower()
    if any(k in q for k in HAZARD_KEYWORDS):
        return {"kind": "hazard"}
    return {"kind": "tourism"}


class EdgeTourRAG:
    def __init__(self, use_compression=True):
        self.retriever = HybridSearch()
        self.use_compression = use_compression

    def answer(self, query, top_n=3):
        where = route(query)
        t0 = time.perf_counter()
        results = self.retriever.search(query, top_n=top_n, where=where)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        context = "\n".join(
            f"[{i}] {doc.metadata['name']}: {doc.page_content}"
            for i, (doc, _) in enumerate(results, start=1)
        )

        compression_ms = 0.0
        if self.use_compression:
            t0 = time.perf_counter()
            context = compress(context, query)
            compression_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        resp = requests.post(OLLAMA_CHAT_URL, json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        generation_s = time.perf_counter() - t0

        return {
            "answer": data["message"]["content"].strip(),
            "sources": [doc.metadata["name"] for doc, _ in results],
            "route": where["kind"],
            "retrieval_ms": retrieval_ms,
            "compression_ms": compression_ms,
            "generation_s": generation_s,
            "prompt_tokens": data.get("prompt_eval_count"),
            "answer_tokens": data.get("eval_count"),
        }


if __name__ == "__main__":
    rag = EdgeTourRAG()
    for q in [
        "Where is the best place to watch the sunrise in Jeju?",
        "Is the Hallasan trail closed?",
        "Is there a typhoon warning?",
        "What is the capital of France?",
    ]:
        r = rag.answer(q)
        print(f"\nQ: {q}  [route: {r['route']}]")
        print(f"A: {r['answer']}")
        print(f"sources: {r['sources']}")
        print(f"retrieval {r['retrieval_ms']:.1f} ms | compression {r['compression_ms']:.0f} ms "
              f"| generation {r['generation_s']:.2f} s "
              f"| prompt {r['prompt_tokens']} tok | answer {r['answer_tokens']} tok")