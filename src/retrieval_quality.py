"""Retrieval quality: semantic vs BM25 vs hybrid.

25 labelled questions (15 tourism + 10 hazard, same as evaluate.py).
For each retriever: Recall@3 = expected source in top 3,
MRR = mean of 1/rank of the expected source (0 if not in top 5).
No generation, retrieval only, so this runs fast.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from hybrid_search import HybridSearch
from bm25_search import BM25Search
from build_index import get_store

# (question, expected keyword in source name, kind)
QUESTIONS = [
    ("What is the best place to watch the sunrise in Jeju?", "seongsan", "tourism"),
    ("Tell me about Manjanggul Lava Tube", "manjanggul", "tourism"),
    ("What is Jeongbang Waterfall?", "jeongbang", "tourism"),
    ("Tell me about Cheonjiyeon Waterfall", "cheonjiyeon", "tourism"),
    ("How do I reach Udo Island?", "udo", "tourism"),
    ("What is Geomunoreum?", "geomunoreum", "tourism"),
    ("Tell me about Hallasan mountain", "hallasan", "tourism"),
    ("What is Bunker de Lumieres?", "bunker", "tourism"),
    ("Tell me about Soesokkak", "soesokkak", "tourism"),
    ("What is Seopjikoji?", "seopjikoji", "tourism"),
    ("Tell me about Yongduam Rock", "yongduam", "tourism"),
    ("What is Bijarim Forest?", "bijarim", "tourism"),
    ("Tell me about Hallim Park", "hallim", "tourism"),
    ("What is Hyeopjae Beach known for?", "hyeopjae", "tourism"),
    ("Tell me about Jeju Stone Park", "stone park", "tourism"),
    ("Is there a typhoon warning in Jeju?", "typhoon", "hazard"),
    ("Is the Hallasan trail closed?", "hallasan", "hazard"),
    ("Is 1100 Road flooded?", "1100", "hazard"),
    ("Are ferries cancelled today?", "ferry", "hazard"),
    ("Is there a heat wave warning?", "heat", "hazard"),
    ("Is there a strong wind advisory?", "wind", "hazard"),
    ("Is Olle Route 7 closed?", "olle", "hazard"),
    ("Is there fog on Hallasan summit?", "fog", "hazard"),
    ("Is there rockfall risk at Geomunoreum?", "rockfall", "hazard"),
    ("Is there a flash flood warning at Cheonjiyeon?", "flash flood", "hazard"),
]

TOP_N = 5


def rank_of(docs, keyword):
    """1-based rank of first doc whose name contains keyword, else 0."""
    for i, doc in enumerate(docs, start=1):
        name = (doc.metadata.get("name") or "").lower()
        text = doc.page_content.lower()
        if keyword in name or keyword in text:
            return i
    return 0


def score(ranks):
    recall3 = sum(1 for r in ranks if 1 <= r <= 3) / len(ranks)
    mrr = sum(1 / r if r else 0 for r in ranks) / len(ranks)
    return recall3, mrr


def main():
    hybrid = HybridSearch()
    bm25 = BM25Search()
    store = get_store()

    ranks = {"semantic": [], "bm25": [], "hybrid": [], "hybrid+filter": []}

    for question, keyword, kind in QUESTIONS:
        sem_docs = [d for d, _ in store.similarity_search_with_score(question, k=TOP_N)]
        bm25_docs = [d for d, _ in bm25.search(question, k=TOP_N)]
        hyb_docs = [d for d, _ in hybrid.search(question, top_n=TOP_N)]
        filt_docs = [d for d, _ in hybrid.search(
            question, top_n=TOP_N, where={"kind": kind})]

        ranks["semantic"].append(rank_of(sem_docs, keyword))
        ranks["bm25"].append(rank_of(bm25_docs, keyword))
        ranks["hybrid"].append(rank_of(hyb_docs, keyword))
        ranks["hybrid+filter"].append(rank_of(filt_docs, keyword))

        print(f"{question[:50]:52} sem={ranks['semantic'][-1]} "
              f"bm25={ranks['bm25'][-1]} hyb={ranks['hybrid'][-1]} "
              f"filt={ranks['hybrid+filter'][-1]}")

    print()
    print(f"{'Retriever':16} {'Recall@3':>9} {'MRR':>7}")
    for name, r in ranks.items():
        recall3, mrr = score(r)
        print(f"{name:16} {recall3:>9.2f} {mrr:>7.3f}")


if __name__ == "__main__":
    main()
