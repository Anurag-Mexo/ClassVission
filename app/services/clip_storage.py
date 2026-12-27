"""Storage abstraction for uploaded/analyzed clips.

Currently persists to local disk under `edge_service/data/clips/<clip_id>/`.
Keep all file I/O behind this class so migrating to Serverpod FileStorage / S3
later only requires swapping the backend implementation.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


class ClipStorage:
    def __init__(self, base_dir: str | Path = "data/clips") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def restore_seed_clips(self, seed_dir: Path) -> None:
        """Copy bundled default analyses into storage if they are not there."""
        if not seed_dir.is_dir():
            return
        for src in seed_dir.iterdir():
            dst = self.base_dir / src.name
            if src.is_dir() and not dst.exists():
                shutil.copytree(src, dst)

    def clip_dir(self, clip_id: int) -> Path:
        d = self.base_dir / str(clip_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def frames_dir(self, clip_id: int) -> Path:
        d = self.clip_dir(clip_id) / "frames"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_thumbnail(self, clip_id: int, jpg_bytes: bytes) -> str:
        path = self.clip_dir(clip_id) / "thumbnail.jpg"
        path.write_bytes(jpg_bytes)
        return str(path)

    def save_frame(self, clip_id: int, frame_idx: int, jpg_bytes: bytes) -> str:
        path = self.frames_dir(clip_id) / f"{frame_idx}.jpg"
        path.write_bytes(jpg_bytes)
        return str(path)

    def save_analysis(self, clip_id: int, summary: dict[str, Any]) -> str:
        path = self.clip_dir(clip_id) / "analysis.json"
        path.write_text(json.dumps(summary, default=str), encoding="utf-8")
        return str(path)

    def save_original_video(self, clip_id: int, src_path: Path, suffix: str = ".mp4") -> str:
        dst = self.clip_dir(clip_id) / f"original{suffix}"
        shutil.copy2(src_path, dst)
        return str(dst)

    def video_path(self, clip_id: int) -> Path:
        return self.clip_dir(clip_id) / "annotated.mp4"

    def thumbnail_path(self, clip_id: int) -> Path:
        return self.clip_dir(clip_id) / "thumbnail.jpg"

    def frame_path(self, clip_id: int, frame_idx: int) -> Path:
        return self.frames_dir(clip_id) / f"{frame_idx}.jpg"

    def load_analysis(self, clip_id: int) -> dict[str, Any] | None:
        path = self.clip_dir(clip_id) / "analysis.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def delete_clip(self, clip_id: int) -> None:
        d = self.base_dir / str(clip_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
