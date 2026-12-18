"""Cache the selected commentary from Quran.com's English Ibn Kathir edition."""
import json
import subprocess
from pathlib import Path

cache = Path(".cache")
for chapter in (1, 31, 49, 55, 67, 112, 113, 114):
    page = 1
    while page:
        path = cache / f"ibn-kathir-{chapter}-{page}.json"
        url = f"https://api.quran.com/api/v4/tafsirs/169/by_chapter/{chapter}?per_page=50&page={page}"
        if not path.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(path)], check=True)
        data = json.loads(path.read_bytes())
        print(chapter, page, len(data["tafsirs"]))
        page = data["pagination"]["next_page"]
