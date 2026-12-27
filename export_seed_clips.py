"""Copy analyzed default videos into seed_clips/ so every deploy ships with them.

Run from edge_service/ after analyzing:  python export_seed_clips.py
Only videos found in Classroom_videos/ are exported (newest analysis of each).
"""
import json
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
defaults = {p.name for p in (ROOT / "Classroom_videos").glob("*.mp4")}
db = sqlite3.connect(ROOT / "data" / "classvision_edge.db")
db.row_factory = sqlite3.Row

latest = {r["filename"]: r for r in db.execute("SELECT * FROM clips ORDER BY id") if r["filename"] in defaults}
shutil.rmtree(ROOT / "seed_clips", ignore_errors=True)
for name, row in sorted(latest.items()):
    src = ROOT / "data" / "clips" / str(row["id"])
    if not (src / "analysis.json").is_file():
        continue
    dst = ROOT / "seed_clips" / str(row["id"])
    shutil.copytree(src, dst)
    data = json.loads((dst / "analysis.json").read_text(encoding="utf-8"))
    for key in ("title", "filename", "subject", "instructor_name", "notes", "classroom_id", "created_at"):
        data[key] = row[key]
    data["tags"] = json.loads(row["tags_json"] or "[]")
    data["is_featured"] = True
    (dst / "analysis.json").write_text(json.dumps(data), encoding="utf-8")
    print("exported", row["id"], name)

missing = sorted(defaults - set(latest))
print("not analyzed yet:", ", ".join(missing) or "none")
