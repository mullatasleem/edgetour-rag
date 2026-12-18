"""Prompt compression with LLMLingua-2 (bert-base multilingual).

Compresses retrieved context before it reaches the local model, so the
1B model reads fewer prompt tokens. Rate 0.7 keeps 70% of tokens:
enough reduction to matter, gentle enough to preserve hazard details
like rainfall amounts. Measured in benchmark_generation.py.
"""
from llmlingua import PromptCompressor

_compressor = None


def _get():
    global _compressor
    if _compressor is None:
        _compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
            use_llmlingua2=True,
            device_map="cpu",
        )
    return _compressor


def compress(context, question=None, rate=0.7):
    result = _get().compress_prompt(
        context, rate=rate, force_tokens=["\n", "?"]
    )
    return result["compressed_prompt"]