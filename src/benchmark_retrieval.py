"""Day 12: retrieval latency benchmarks.

Times the three retrievers (semantic Chroma, BM25 keyword, hybrid RRF)
over a fixed query set. Warm-up first, then repeated runs; reports
mean / median / p95 latency in milliseconds. These numbers go into
the README benchmark table.
"""

import statistics
import time

from hybrid_search import HybridSearch

QUERIES = [
    "best sunrise viewpoint in Jeju",
    "is the Hallasan trail closed",
    "typhoon warning Jeju",
    "best beach for swimming",
    "waterfall near Seogwipo",
    "성산일출봉",
    "ferry to Mokpo cancelled",
    "museum about haenyeo divers",
    "easy hiking trail for beginners",
    "where can I see lava tubes",
]

REPEATS = 20
TOP_N = 5


def time_retriever(name, search_fn):
    # warm-up: first call pays model/cache costs; never time it
    search_fn(QUERIES[0])
    latencies_ms = []
    for _ in range(REPEATS):
        for q in QUERIES:
            start = time.perf_counter()
            search_fn(q)
            latencies_ms.append((time.perf_counter() - start) * 1000)
    latencies_ms.sort()
    mean = statistics.mean(latencies_ms)
    median = statistics.median(latencies_ms)
    p95 = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
    print(f"{name:<10} mean {mean:7.2f} ms | median {median:7.2f} ms | "
          f"p95 {p95:7.2f} ms | min {latencies_ms[0]:7.2f} | max {latencies_ms[-1]:7.2f}")


if __name__ == "__main__":
    print("loading retrievers...")
    start = time.perf_counter()
    hybrid = HybridSearch()
    load_s = time.perf_counter() - start
    print(f"hybrid load time (model + index + BM25): {load_s:.2f} s\n")

    store = hybrid.store
    bm25 = hybrid.bm25

    print(f"{len(QUERIES)} queries x {REPEATS} repeats "
          f"= {len(QUERIES) * REPEATS} timed searches each\n")
    time_retriever("semantic",
                   lambda q: store.similarity_search_with_score(q, k=TOP_N))
    time_retriever("bm25", lambda q: bm25.search(q, k=TOP_N))
    time_retriever("hybrid", lambda q: hybrid.search(q, top_n=TOP_N))