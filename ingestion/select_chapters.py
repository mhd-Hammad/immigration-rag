"""Pick the employment-based Policy Manual chapters to download."""

import json
from collections import Counter
from pathlib import Path

# (volume, part) pairs in scope for employment-based immigration.
KEEP = {
    (1, "E"),  # Adjudication procedures (evidence, RFEs, NOIDs, decisions)
    (2, "A"),  # Nonimmigrant policies and procedures (general, extensions, change of status)
    (2, "L"),  # Intracompany transferees (L-1)
    (2, "M"),  # Extraordinary ability (O)
    (2, "P"),  # USMCA professionals (TN)
    (6, "E"),  # Employment-based immigration (PERM, ability to pay)
    (6, "F"),  # Employment-based classifications (EB-1, EB-2, EB-3)
    (7, "A"),  # Adjustment of status policies and procedures
    (7, "B"),  # 245(a) adjustment (bars, 245(k))
    (7, "E"),  # Employment-based adjustment (AC21 portability)
}

# Extra chapters our cases cite
EXTRA_CHAPTERS = [
    "https://www.uscis.gov/policy-manual/volume-1-part-b-chapter-2",   # Signatures (11 AAO decisions)
    "https://www.uscis.gov/policy-manual/volume-8-part-j-chapter-2",   # Fraud and misrepresentation
    "https://www.uscis.gov/policy-manual/volume-8-part-j-chapter-3",
]

DIR = Path("data/raw/policy_manual")
chapters = json.loads((DIR / "chapters_toc.json").read_text(encoding="utf-8"))
selected = [c for c in chapters if (c["volume"], c["part"]) in KEEP]
urls = [c["url"] for c in selected] + [u for u in EXTRA_CHAPTERS if u not in {c["url"] for c in selected}]

(DIR / "selected_chapters.txt").write_text("\n".join(urls) + "\n", encoding="utf-8")

for key, n in sorted(Counter(f"V{c['volume']} Part {c['part']}" for c in selected).items()):
    print(f"{key}: {n}")
print(f"extra chapters: {len(urls) - len(selected)}")
print(f"total: {len(urls)}")
