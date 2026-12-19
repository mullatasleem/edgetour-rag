"""Multilingual embeddings experiment.

Korean questions against the English corpus, semantic retrieval only.
Compares the shipped English-focused model against a multilingual
model of the same family and dimension (384). Documents are pulled
from the existing Chroma index so both models rank the same chunks.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from sentence_transformers import SentenceTransformer

from build_index import get_store

MODELS = [
    "all-MiniLM-L6-v2",                        # shipped, English-focused
    "paraphrase-multilingual-MiniLM-L12-v2",   # multilingual, 384-dim
]

# (Korean question, expected keyword in source name/text)
QUESTIONS = [
    ("성산일출봉에서 일출을 볼 수 있나요?", "seongsan"),
    ("한라산 탐방로가 폐쇄되었나요?", "hallasan"),
    ("태풍 경보가 있나요?", "typhoon"),
    ("정방폭포에 대해 알려주세요", "jeongbang"),
    ("만장굴은 어떤 곳인가요?", "manjanggul"),
    ("우도에 어떻게 가나요?", "udo"),
    ("협재해수욕장은 무엇으로 유명한가요?", "hyeopjae"),
    ("올레길 7코스가 폐쇄되었나요?", "olle"),
    ("천지연폭포에 대해 알려주세요", "cheonjiyeon"),
    ("비자림은 어떤 숲인가요?", "bijarim"),
]


def rank_of(order, docs, metas, keyword):
    for rank, idx in enumerate(order[:5], start=1):
        name = (metas[idx].get("name") or "").lower()
        if keyword in name or keyword in docs[idx].lower():
            return rank
    return 0


def main():
    store = get_store()
    data = store.get()
    docs = data["documents"]
    metas = data["metadatas"]
    print(f"Chunks in index: {len(docs)}")

    for model_name in MODELS:
        print(f"\n=== {model_name} ===")
        model = SentenceTransformer(model_name)
        doc_emb = model.encode(docs, normalize_embeddings=True,
                               show_progress_bar=False)
        q_emb = model.encode([q for q, _ in QUESTIONS],
                             normalize_embeddings=True,
                             show_progress_bar=False)
        sims = q_emb @ doc_emb.T

        ranks = []
        for (question, keyword), row in zip(QUESTIONS, sims):
            order = np.argsort(-row)
            r = rank_of(order, docs, metas, keyword)
            ranks.append(r)
            top_name = metas[order[0]].get("name")
            print(f"{question}  rank={r}  top1={top_name}")

        recall3 = sum(1 for r in ranks if 1 <= r <= 3) / len(ranks)
        mrr = sum(1 / r if r else 0 for r in ranks) / len(ranks)
        print(f"{model_name}: Recall@3 {recall3:.2f}, MRR {mrr:.3f}")


if __name__ == "__main__":
    main()
