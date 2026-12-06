"""Sinh bảng ánh xạ [n] -> khóa BibTeX -> file PDF từ thesis_latex/main.bbl (chạy sau khi biên dịch).

python scripts/make_reference_mapping.py > references/REFERENCE_MAPPING.csv
"""
import csv, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
keys = re.findall(r"\\entry\{([^}]+)\}", (ROOT / "thesis_latex/main.bbl").read_text(encoding="utf-8"))
inv = {r["key"]: r["filename"] for r in csv.DictReader(open(ROOT / "references/open_access_pdfs.tsv"), delimiter="\t")}
w = csv.writer(sys.stdout); w.writerow(["n", "bibkey", "pdf_file", "pdf_present"])
for i, k in enumerate(keys, 1):
    f = inv.get(k, ""); w.writerow([i, k, f, bool(f) and (ROOT / "references/pdfs" / f).exists()])
