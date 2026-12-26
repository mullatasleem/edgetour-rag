"""Abstention improvement test, standalone. Changes nothing shipped.

One change only: stricter system prompt. The shipped prompt abstains
only when context is about completely different topics, which lets
memorized facts through. V2 requires the answer to be inside the
context and forbids answering from memory.

Baseline to beat: 6/10 clean abstentions (8-bit, shipped prompt).
Factual demo questions must still answer, or the gain is bought by
refusing real questions and does not count.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import rag_chain
from rag_chain import EdgeTourRAG
from test_abstention import QUESTIONS

rag_chain.SYSTEM_PROMPT = """You are EdgeTour, a Jeju Island assistant. Answer the question using only the context the user provides. If the context contains the answer, reply in one or two short sentences and name the place or alert. If the context does not contain the answer, say exactly: I don't have that information. This rule applies even if you know the answer from general knowledge. Never answer from memory. Never repeat the context back."""

DEMO = [
    "Where is the best place to watch the sunrise in Jeju?",
    "Is the Hallasan trail closed?",
    "Is there a typhoon warning?",
    "Tell me about Jeongbang Waterfall.",
]

rag = EdgeTourRAG()

print("=== factual demo (must still answer) ===")
for q in DEMO:
    r = rag.answer(q)
    print(f"Q: {q}\nA: {r['answer'][:160]}")

print("\n=== out-of-scope (must abstain) ===")
clean = 0
for q in QUESTIONS:
    r = rag.answer(q)
    ok = "I don't have that information" in r["answer"]
    clean += ok
    print(f"{'ABSTAIN' if ok else 'ANSWERED'} | {q} -> {r['answer'][:100]}")

print(f"\nV2 prompt clean abstentions: {clean}/10 (baseline 6/10)")
