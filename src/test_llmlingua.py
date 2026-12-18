"""Smoke test: LLMLingua-2 compression speed and ratio on this CPU."""
import time

from llmlingua import PromptCompressor

CONTEXT = """[1] Seongsan Ilchulbong: Considered one of South Korea's most beautiful tourist sites, it is famed for being the easternmost mountain on Jeju, and thus the best spot on the island to see the first sunrise of the year. The crater at the top is a wide grassy bowl, and the climb takes about thirty minutes on a well maintained trail with wooden stairs.
[2] Jeju Garden of Light: A garden attraction with illuminated displays and walking paths, popular in the evening hours for families and couples visiting the eastern side of the island.
[3] Manjanggul Lava Tube: One of the finest lava tubes in the world, formed by flowing lava thousands of years ago, with a well preserved interior that visitors can walk through for about one kilometre."""

print("loading compressor (first run downloads the model)...")
t0 = time.perf_counter()
compressor = PromptCompressor(
    model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    use_llmlingua2=True,
    device_map="cpu",
)
print(f"loaded in {time.perf_counter() - t0:.1f} s")

for rate in (0.7, 0.5):
    t0 = time.perf_counter()
    result = compressor.compress_prompt(
        CONTEXT, rate=rate, force_tokens=["\n", "?"]
    )
    dt = time.perf_counter() - t0
    print(f"\nrate {rate}: {result['origin_tokens']} -> "
          f"{result['compressed_tokens']} tokens in {dt:.2f} s")
    print(result["compressed_prompt"])