"""Build the private local study corpus from source-labelled, checked snapshots."""
import csv
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path

cache = Path(".cache")
sources = []


def read_source(name):
    raw = (cache / name).read_bytes()
    sources.append({"name": name, "sha256": hashlib.sha256(raw).hexdigest()})
    return raw.decode("utf-8-sig")


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


hadith = {}
rows = iter(read_source("hadith.csv").splitlines(keepends=True))
reader = csv.reader(rows)
metadata = next(reader)[0]
assert "https://hadeethenc.com/en" in metadata and "v1.25.0" in metadata
fields = next(reader)
for row in reader:
    entry = dict(zip(fields, row, strict=True))
    if entry["grade"] not in {"[Authentic hadith]", "[Authentic]", "Authentic hadith"}:
        continue
    if entry["takhrij"] not in {"[Narrated by Bukhari & Muslim]", "[Agreed upon]"}:
        continue
    key = entry["id"]
    text = entry["hadith_text"]
    assert key.isdigit() and entry["link"] == f"https://hadeethenc.com/en/browse/hadith/{key}"
    assert text.strip() and key not in hadith
    if text not in hadith.values():
        hadith[key] = text

catalog = json.loads(read_source("tafsirs.json"))["tafsirs"]
assert any(item["id"] == 169 and item["name"] == "Ibn Kathir (Abridged)"
           and item["language_name"] == "english" for item in catalog)
tafsir = {}
for chapter, count in {1: 7, 31: 34, 49: 18, 55: 78, 67: 30, 112: 4, 113: 5, 114: 6}.items():
    records = []
    for page in range(1, (count + 49) // 50 + 1):
        records.extend(json.loads(read_source(f"ibn-kathir-{chapter}-{page}.json"))["tafsirs"])
    assert [r["verse_key"] for r in records] == [f"{chapter}:{i}" for i in range(1, count + 1)]
    for item in records:
        assert item["resource_id"] == 169 and item["slug"] == "en-tafisr-ibn-kathir"
        if not item["text"]:  # grouped commentary starts only at the first verse
            continue
        parser = PlainText()
        parser.feed(item["text"])
        text = " ".join(" ".join(parser.parts).split())
        if text and text not in tafsir.values():
            tafsir[item["verse_key"]] = text

quran = read_source("quran-train.txt")
held = read_source("quran-eval.txt")
assert len(quran.splitlines()) == 6185 and len(held.splitlines()) == 51
assert len(hadith) > 700 and len(tafsir) > 30
sections = [quran, metadata + "\n" + "\n\n".join(
    f"[Hadith HadeethEnc {key}] {text}" for key, text in hadith.items()),
    "\n\n".join(f"[Tafsir Ibn Kathir {key}] {text}" for key, text in tafsir.items())]
extra = " ".join(" ".join(sections[1:]).lower().split())
for line in held.splitlines():
    verse = line.split("] ", 1)[1].lower()
    if len(verse.split()) >= 6 and verse in extra:
        raise ValueError(f"Holdout overlap: {line[:12]}")
corpus = "\n\n".join(sections)
(cache / "islamic-train.txt").write_text(corpus, encoding="utf-8")
manifest = dict(sources=sources, hadith_ids=list(hadith), tafsir_starts=list(tafsir),
                corpus_sha256=hashlib.sha256(corpus.encode()).hexdigest())
(cache / "islamic-manifest.json").write_text(json.dumps(manifest, indent=2))
print(len(hadith), "hadith,", len(tafsir), "commentary sections,", len(corpus.split()), "words")
