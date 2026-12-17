import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, ".bench-libs")
from openpyxl import load_workbook

path = Path("evaluation/local-model-mmm.xlsx")
if hashlib.sha256(path.read_bytes()).hexdigest() != "c16d6b8baca9fe973ea2c4b496b94e77883bccb50ccb10cff1d80086d20a1b86":
    raise ValueError("Unexpected source version")
sheet = load_workbook(path, read_only=True, data_only=True).active
languages = {"Hindi":"hi", "Telugu":"te", "Tamil":"ta"}
with open("evaluation/mmm.private.jsonl","w", encoding="utf-8") as out:
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[32] in languages and row[7] in ("Fake","Real") and row[1] and row[16]:
            data = dict(id=row[2], language=languages[row[32]], date=str(row[0]), title=row[1],
                        translation=row[16], label=row[7])
            out.write(json.dumps(data, ensure_ascii=False)+"\n")
