"""Day 13: metadata filter tests.

First prints the real kind/category values in the corpus (so we filter on
values that actually exist), then runs each query with and without a filter.
Watch two things: every filtered result must match the filter, and whether
the filter helps or hurts rank 1.
"""
from collections import Counter

from hybrid_search import HybridSearch

h = HybridSearch()

print("kind values:    ", Counter(c.metadata.get("kind") for c in h.bm25.chunks))
print("category values:", Counter(c.metadata.get("category") for c in h.bm25.chunks))

CASES = [
    ("typhoon warning Jeju", {"kind": "hazard"}),
    ("typon warning jeju", {"kind": "hazard"}),          # misspelling
    ("best sunrise viewpoint in Jeju", {"kind": "tourism"}),
    ("성산일출봉 sunrise", {"kind": "tourism"}),           # Korean + English
    ("is the ferry to Mokpo running", {"kind": "hazard"}),
    ("best place to propose at sunset", {"kind": "tourism"}),  # absent keywords
]

for query, where in CASES:
    print(f"\n=== '{query}' ===")
    print(f"-- no filter --")
    for doc, score in h.search(query, top_n=3):
        m = doc.metadata
        print(f"{score:.4f} | {m['name']} [{m['kind']}/{m.get('category', '')}]")
    print(f"-- where={where} --")
    for doc, score in h.search(query, top_n=3, where=where):
        m = doc.metadata
        print(f"{score:.4f} | {m['name']} [{m['kind']}/{m.get('category', '')}]")