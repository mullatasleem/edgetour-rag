"""Abstention prompt V3, standalone. Changes nothing shipped.

V2 reached 10/10 abstentions but over-abstained on the Hallasan trail
closure demo. V3 keeps the never-answer-from-memory rule and softens
containment back to topic mention, closer to the shipped prompt.
Pass bar: abstentions above 6/10 AND all 4 factual demos answer.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import rag_chain
from rag_chain import EdgeTourRAG
from test_abstention import QUESTIONS

rag_chain.SYSTEM_PROMPT = """You are EdgeTour, a Jeju Island assistant. Answer the question using only the context the user provides. If the context mentions the topic of the question, answer in one or two short sentences and name the place or alert, using only facts from the context. If the context does not contain the answer, say exactly: I don't have that information. This rule applies even if you know the answer from general knowledge. Never answer from memory. Never repeat the context back."""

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

print(f"\nV3 prompt clean abstentions: {clean}/10 (baseline 6/10, V2 10/10 with 1 factual refusal)")
