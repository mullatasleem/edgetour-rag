"""Add Bijarim Forest as a curated entry.

Evaluation Q12 and retrieval-quality checks found Bijarim missing from
the corpus entirely. Facts verified 19 Dec 2026: Pyeongdae-ri,
Gujwa-eup, Jeju City; about 2,800 Torreya nucifera nutmeg yew trees,
500-800 years old; Natural Monument No. 374; 448,758 m2;
coordinates 33.4850, 126.8103.
"""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")

PATH = "data/tourism_jeju.json"

with open(PATH, encoding="utf-8") as f:
    data = json.load(f)

if any("bijarim" in (e.get("name") or "").lower() for e in data):
    print("Bijarim already present, nothing to do.")
    sys.exit(0)

entry = {
    "name": "Bijarim Forest",
    "name_ko": "비자림",
    "category": "tourism",
    "subcategory": "attraction",
    "description": (
        "Bijarim Forest (Korean: 비자림) is a protected forest in "
        "Pyeongdae-ri, Gujwa-eup, Jeju City, on the northeast side of "
        "Jeju Island. It holds about 2,800 nutmeg yew trees "
        "(Torreya nucifera, called bija in Korean) that are 500 to 800 "
        "years old, growing over 448,758 square metres. It is "
        "designated Natural Monument No. 374 and is known as the "
        "largest single stand of nutmeg yew trees in the world. "
        "A flat trail of about 2.2 km covered in red volcanic scoria "
        "winds through the dense green forest."
    ),
    "latitude": 33.4850,
    "longitude": 126.8103,
    "address": "55 Bijasup-gil, Gujwa-eup, Jeju City, Jeju Island, South Korea",
    "source": "curated",
    "id": f"jeju-{len(data) + 1:04d}",
}

data.append(entry)

with open(PATH, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"Added {entry['name']} as {entry['id']}. Tourism entries now: {len(data)}")
