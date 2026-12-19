"""Swap shipped embeddings to the multilingual model.

Measured 19 Dec 2026: Korean Recall@3 0.00 (all-MiniLM-L6-v2) vs
0.50 (paraphrase-multilingual-MiniLM-L12-v2), same 384 dimensions.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

OLD = 'MODEL_NAME = "all-MiniLM-L6-v2"'
NEW = 'MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"'

for path in ["src/build_index.py", "src/embed.py"]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if OLD not in text:
        print(f"{path}: MODEL_NAME line not found, skipped")
        continue
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(OLD, NEW))
    print(f"{path}: swapped to multilingual model")
