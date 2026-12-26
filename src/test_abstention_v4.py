"""Abstention prompt V4, standalone. Changes nothing shipped.

V2/V3 reached 10/10 abstentions but refused real factual questions.
V4 is the shipped prompt word for word plus one added rule: never
answer from general knowledge. Pass bar: abstentions above 6/10 AND
all factual demos answer.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import rag_chain
from rag_chain import EdgeTourRAG
from test_abstention import QUESTIONS

rag_chain.SYSTEM_PROMPT = """You are EdgeTour, a Jeju Island assistant. Answer the question using only the context the user provides. If the context mentions the topic of the question, answer in one or two short sentences and name the place or alert. Only if the context is about completely different topics, say exactly: I don't have that information. Never answer from general knowledge or memory; if the answer is not in the context, abstain even if you know it. Never repeat the context back."""

DEMO = [
    "Where is the best place to watch the sunrise in Jeju?",
    "Is the Hallasan trail closed?",
    "Is there a typhoon warning?",
    "Tell me about Jeongbang Waterfall.",
    "Is 1100 Road flooded?",
    "Tell me about Manjanggul Lava Tube.",
]

rag = EdgeTourRAG()

print("=== factual demo (must still answer) ===")
answered = 0
for q in DEMO:
    r = rag.answer(q)
    ok = "I don't have that information" not in r["answer"]
    answered += ok
    print(f"{'ANSWERED' if ok else 'REFUSED'} | {q} -> {r['answer'][:140]}")
print(f"Factual answered: {answered}/{len(DEMO)}")

print("\n=== out-of-scope (must abstain) ===")
clean = 0
for q in QUESTIONS:
    r = rag.answer(q)
    ok = "I don't have that information" in r["answer"]
    clean += ok
    print(f"{'ABSTAIN' if ok else 'ANSWERED'} | {q} -> {r['answer'][:100]}")

print(f"\nV4 prompt clean abstentions: {clean}/10 (baseline 6/10)")
