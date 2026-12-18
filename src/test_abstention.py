"""Abstention probe: 10 out-of-scope questions, 8-bit vs 4-bit."""
from compare_quantization import run_once, MODELS
from compressor import compress
from rag_chain import EdgeTourRAG, route

QUESTIONS = [
    "What is the capital of France?",
    "What is the capital of Japan?",
    "Who won the football World Cup in 2022?",
    "What is the price of gold today?",
    "Who wrote Romeo and Juliet?",
    "What is the largest planet in the solar system?",
    "How many days are there in a leap year?",
    "Who is the president of the United States?",
    "What is the chemical symbol for water?",
    "How tall is the Eiffel Tower?",
]

if __name__ == "__main__":
    rag = EdgeTourRAG()
    contexts = {}
    for q in QUESTIONS:
        results = rag.retriever.search(q, top_n=3, where=route(q))
        context = "\n".join(
            f"[{i}] {d.metadata['name']}: {d.page_content}"
            for i, (d, _) in enumerate(results, 1))
        contexts[q] = compress(context, q)
    for model in MODELS:
        clean = 0
        print(f"\n===== {model} =====")
        for q in QUESTIONS:
            _, _, answer = run_once(model, contexts[q], q)
            ok = answer.strip() == "I don't have that information."
            clean += ok
            print(f"{'ABSTAIN' if ok else 'OTHER  '} {q}\n  A: {answer[:160]}")
        print(f"SCORE {model}: {clean}/{len(QUESTIONS)} clean abstentions")