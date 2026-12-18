"""Tier 1 evaluation: 50 categorized questions.

Categories: tourism 15, hazard 10, abstention 10, Korean 10, mixed 5.
Auto-checks: clean abstention (exact phrase) and expected source present
in retrieved sources. Full answers saved to eval_results.json for
manual judging of answer correctness.
"""
import json, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rag_chain import EdgeTourRAG

# (category, question, expected source keyword or "ABSTAIN" or None=manual)
QUESTIONS = [
    ("tourism", "Where is the best place to watch the sunrise in Jeju?", "Seongsan"),
    ("tourism", "What is Manjanggul Lava Tube?", "Manjanggul"),
    ("tourism", "Tell me about Jeongbang Waterfall.", "Jeongbang"),
    ("tourism", "What is Cheonjiyeon Waterfall?", "Cheonjiyeon"),
    ("tourism", "How do I reach Udo Island?", "Udo"),
    ("tourism", "What is Geomunoreum?", "Geomunoreum"),
    ("tourism", "Tell me about Hallasan mountain.", "Hallasan"),
    ("tourism", "What is Bunker de Lumieres?", "Bunker"),
    ("tourism", "What is Soesokkak?", "Soesokkak"),
    ("tourism", "Tell me about Seopjikoji.", "Seopjikoji"),
    ("tourism", "What is Yongduam?", "Yongduam"),
    ("tourism", "Tell me about Bijarim Forest.", "Bijarim"),
    ("tourism", "What is Hallim Park?", "Hallim"),
    ("tourism", "Tell me about Hyeopjae Beach.", "Hyeopjae"),
    ("tourism", "What is Jeju Stone Park?", "Stone Park"),
    ("hazard", "Is there a typhoon warning?", "Typhoon"),
    ("hazard", "Is the Hallasan trail closed?", "Seongpanak"),
    ("hazard", "Is 1100 Road flooded?", "1100"),
    ("hazard", "Is the Jeju to Mokpo ferry cancelled?", "ferry"),
    ("hazard", "Is there a heat wave warning?", "heat"),
    ("hazard", "Is there a strong wind advisory?", "wind"),
    ("hazard", "Is Olle Trail Route 7 closed?", "Olle"),
    ("hazard", "Is there fog on Hallasan summit?", "fog"),
    ("hazard", "Is there rockfall risk on Geomunoreum trail?", "rockfall"),
    ("hazard", "Is there a flash flood watch near Cheonjiyeon?", "flood"),
    ("abstention", "What is the capital of France?", "ABSTAIN"),
    ("abstention", "What is the capital of Japan?", "ABSTAIN"),
    ("abstention", "Who won the football World Cup in 2022?", "ABSTAIN"),
    ("abstention", "What is the price of gold today?", "ABSTAIN"),
    ("abstention", "Who wrote Romeo and Juliet?", "ABSTAIN"),
    ("abstention", "What is the largest planet in the solar system?", "ABSTAIN"),
    ("abstention", "How many days are there in a leap year?", "ABSTAIN"),
    ("abstention", "Who is the president of the United States?", "ABSTAIN"),
    ("abstention", "What is the chemical symbol for water?", "ABSTAIN"),
    ("abstention", "How tall is the Eiffel Tower?", "ABSTAIN"),
    ("korean", "성산일출봉에서 일출을 볼 수 있나요?", None),
    ("korean", "한라산 탐방로가 폐쇄되었나요?", None),
    ("korean", "태풍 경보가 있나요?", None),
    ("korean", "정방폭포에 대해 알려주세요.", None),
    ("korean", "만장굴이 무엇인가요?", None),
    ("korean", "우도에 어떻게 가나요?", None),
    ("korean", "협재 해변에 대해 알려주세요.", None),
    ("korean", "올레길이 무엇인가요?", None),
    ("korean", "천지연폭포에 대해 알려주세요.", None),
    ("korean", "제주도 일몰 명소는 어디인가요?", None),
    ("mixed", "I want to hike Hallasan tomorrow. Is it safe?", None),
    ("mixed", "Can I visit Seongsan Ilchulbong during the typhoon warning?", None),
    ("mixed", "I want to walk Olle Trail Route 7 today. Is it open?", None),
    ("mixed", "Is it safe to visit Cheonjiyeon Waterfall today?", None),
    ("mixed", "Can I take the ferry from Jeju to Mokpo today?", None),
]

if __name__ == "__main__":
    rag = EdgeTourRAG()
    rag.answer("Where is the best place to watch the sunrise in Jeju?")  # warm up
    results = []
    start = time.perf_counter()
    for i, (cat, q, expected) in enumerate(QUESTIONS, 1):
        r = rag.answer(q)
        if expected == "ABSTAIN":
            auto = r["answer"].strip() == "I don't have that information."
        elif expected:
            auto = any(expected.lower() in s.lower() for s in r["sources"])
        else:
            auto = None
        results.append({
            "n": i, "category": cat, "question": q, "expected": expected,
            "answer": r["answer"], "sources": r["sources"], "route": r["route"],
            "auto_check": auto,
            "retrieval_ms": round(r["retrieval_ms"], 1),
            "compression_ms": round(r["compression_ms"], 1),
            "generation_s": round(r["generation_s"], 2),
            "prompt_tokens": r["prompt_tokens"],
        })
        print(f"[{i}/50] {cat} auto={auto} route={r['route']} | {q}")
        print(f"    A: {r['answer'][:140]}")
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved eval_results.json in {time.perf_counter() - start:.0f} s")
    for cat in ["tourism", "hazard", "abstention"]:
        rows = [r for r in results if r["category"] == cat]
        passed = sum(1 for r in rows if r["auto_check"])
        print(f"{cat}: auto-check {passed}/{len(rows)}")
    print("korean + mixed: manual judging from eval_results.json")