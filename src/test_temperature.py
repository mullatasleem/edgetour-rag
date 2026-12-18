"""Temperature test: abstention at temperature 0 vs 0.2, 8-bit model."""
import json

import requests

from compressor import compress
from rag_chain import EdgeTourRAG, SYSTEM_PROMPT, MODEL, route
from test_abstention import QUESTIONS

URL = "http://localhost:11434/api/chat"


def run_temp(context, question, temperature):
    text = ""
    with requests.post(URL, json={"model": MODEL, "stream": True,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        "options": {"temperature": temperature}}, stream=True, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line: continue
            text += json.loads(line).get("message", {}).get("content", "")
    return text.strip()


if __name__ == "__main__":
    rag = EdgeTourRAG()
    contexts = {}
    for q in QUESTIONS:
        results = rag.retriever.search(q, top_n=3, where=route(q))
        context = "\n".join(
            f"[{i}] {d.metadata['name']}: {d.page_content}"
            for i, (d, _) in enumerate(results, 1))
        contexts[q] = compress(context, q)
    for temp in (0.2, 0.0):
        clean = 0
        print(f"\n===== temperature {temp} =====")
        for q in QUESTIONS:
            answer = run_temp(contexts[q], q, temp)
            ok = answer.strip() == "I don't have that information."
            clean += ok
            print(f"{'ABSTAIN' if ok else 'OTHER  '} {q}\n  A: {answer[:160]}")
        print(f"SCORE temperature {temp}: {clean}/{len(QUESTIONS)} clean abstentions")