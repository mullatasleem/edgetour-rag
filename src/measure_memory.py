"""Measure RAM: this Python process (retrieval + compression) and Ollama."""
import os, threading, time

import psutil

from rag_chain import EdgeTourRAG


def ollama_rss_mb():
    total = 0
    for p in psutil.process_iter(["name"]):
        try:
            if p.info["name"] and "ollama" in p.info["name"].lower():
                total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 1024 / 1024


if __name__ == "__main__":
    rag = EdgeTourRAG()
    rag.answer("Where is the best place to watch the sunrise in Jeju?")  # warm up
    me = psutil.Process(os.getpid())
    print(f"python process RSS: {me.memory_info().rss / 1024 / 1024:.0f} MB")
    print(f"ollama RSS before: {ollama_rss_mb():.0f} MB")
    peak = [ollama_rss_mb()]
    stop = False

    def sampler():
        while not stop:
            peak[0] = max(peak[0], ollama_rss_mb())
            time.sleep(0.2)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    r = rag.answer("Is the Hallasan trail closed?")
    stop = True
    t.join()
    print(f"answer: {r['answer']}")
    print(f"ollama peak RSS during generation: {peak[0]:.0f} MB")
    print(f"python process RSS after: {me.memory_info().rss / 1024 / 1024:.0f} MB")