"""Split the Quran JSON Pickthall edition by complete surahs."""
import hashlib
import json
from pathlib import Path

cache = Path(".cache")
raw = (cache / "pickthall.json").read_bytes()
if hashlib.sha256(raw).hexdigest() != "4860928bde0e064838774b382f1cdbce92918c960a83136f6369e5b3cd675e76":
    raise ValueError("Unexpected edition. Verify the source before changing the checksum.")
chapters = json.loads(raw)
assert [c["id"] for c in chapters] == list(range(1, 115))
train, evaluation = [], []
for chapter in chapters:
    number = chapter["id"]
    rows = evaluation if number in {93, 94, 95, 96, 97} else train
    for index, verse in enumerate(chapter["verses"], 1):
        assert index == verse["id"] and verse["translation"].strip()
        rows.append(f"[{number}:{index}] {verse['translation']}")
assert len(train) + len(evaluation) == 6236
for name, rows in [("train", train), ("eval", evaluation)]:
    (cache / f"quran-{name}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(name, len(rows), "verses")
