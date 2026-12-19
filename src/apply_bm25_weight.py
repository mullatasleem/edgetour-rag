"""Weight BM25 double in RRF fusion.

Measured 19 Dec 2026: multilingual embeddings fixed Korean retrieval
(Recall@3 0.00 to 0.50) but English hybrid+filter dipped 1.00 to
0.96, while BM25 alone stayed 1.00. Exact place names matter in this
corpus, so the keyword list gets double weight in fusion.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

PATH = "src/hybrid_search.py"
with open(PATH, encoding="utf-8") as f:
    lines = f.readlines()

# Line 48 (index 47) is the BM25 (kw) loop's score line.
target = lines[47]
assert 'entry["score"] += 1.0' in target, f"Unexpected line 48: {target}"
lines[47] = target.replace(
    "1.0 / (self.rrf_k + rank)",
    "2.0 / (self.rrf_k + rank)  # BM25 weighted double: exact names matter",
)

with open(PATH, "w", encoding="utf-8") as f:
    f.writelines(lines)

print("BM25 weight applied:", lines[47].strip())
