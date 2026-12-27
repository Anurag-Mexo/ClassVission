from __future__ import annotations

import gc
import os
from dataclasses import asdict, dataclass, field
from math import hypot
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from app.services.pose_attention import score_pose

from app.services.expression import ExpressionEstimator

try:
    from app.services.pose_onnx import PoseModel
    _HAS_YOLO = True
except Exception:
    PoseModel = None
    _HAS_YOLO = False


@dataclass
class StudentFrameSnapshot:
    student_id: str
    label: str
    bbox: list[int]  # [x1, y1, x2, y2]
    zone: str
    engagement_score: float
    attention_score: float
    overall_score: float
    status: str  # "focused" | "engaged" | "active"
    expression: str = "unknown"
    expression_confidence: float = 0.0
    is_teacher_candidate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StudentSummary:
    student_id: str
    label: str
    avg_engagement: float
    avg_attention: float
    overall_score: float
    frames_seen: int
    dominant_status: str
    dominant_expression: str
    zone: str
    last_bbox: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameAnalysis:
    frame_index: int
    timestamp_sec: float
    headcount: int
    excluded_count: int
    zone_occupancy: dict[str, int]
    engagement_score: float
    attention_score: float
    class_score: float
    dominant_activity: str
    dominant_expression: str
    detector: str
    students: list[StudentFrameSnapshot] = field(default_factory=list)
    frame_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": self.timestamp_sec,
            "headcount": self.headcount,
            "excluded_count": self.excluded_count,
            "zone_occupancy": self.zone_occupancy,
            "engagement_score": self.engagement_score,
            "attention_score": self.attention_score,
            "class_score": self.class_score,
            "dominant_activity": self.dominant_activity,
            "dominant_expression": self.dominant_expression,
            "detector": self.detector,
            "students": [s.to_dict() for s in self.students],
            "frame_url": self.frame_url,
        }


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


class _StudentTrack:
    def __init__(self, numeric_id: int, centroid: tuple[float, float], bbox: tuple[int, int, int, int], frame_idx: int) -> None:
        self.numeric_id = numeric_id
        self.student_id = f"S{numeric_id}"
        self.label = f"Student {numeric_id}"
        self.centroid = centroid
        self.centroids: list[tuple[float, float]] = [centroid]
        self.bbox = bbox
        self.heights: list[int] = [max(1, bbox[3] - bbox[1])]
        self.last_seen_frame = frame_idx
        self.missing_count = 0
        self.ema_engagement: float | None = None
        self.ema_attention: float | None = None
        self.engagements: list[float] = []
        self.attentions: list[float] = []
        self.statuses: list[str] = []
        self.expressions: list[str] = []
        self.zones: list[str] = []
        self.teacher_votes = 0
        self.total_votes = 0

    def smooth(self, eng: float, att: float, alpha: float = 0.35) -> tuple[float, float, float]:
        if self.ema_engagement is None or self.ema_attention is None:
            self.ema_engagement = eng
            self.ema_attention = att
        else:
            self.ema_engagement = alpha * eng + (1.0 - alpha) * self.ema_engagement
            self.ema_attention = alpha * att + (1.0 - alpha) * self.ema_attention
        s_eng = round(self.ema_engagement, 1)
        s_att = round(self.ema_attention, 1)
        s_ov = round(s_eng * 0.55 + s_att * 0.45, 1)
        return s_eng, s_att, s_ov


def estimate_video_loudness_timeline(video_path: Path, timestamps_sec: list[float]) -> tuple[list[float], float]:
    """Compute per-frame loudness (dBFS/approx SPL) via ffmpeg PCM if available, else deterministic fallback."""
    import shutil, subprocess, tempfile, wave

    n = len(timestamps_sec)
    if n == 0:
        return [], 45.0

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                wav_path = Path(tf.name)
            try:
                cmd = [
                    ffmpeg_bin, "-y", "-threads", "1", "-i", str(video_path), "-vn",
                    "-ac", "1", "-ar", "8000", "-f", "wav", str(wav_path),
                ]
                proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
                if proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 100:
                    with wave.open(str(wav_path), "rb") as wf:
                        sr = wf.getframerate() or 8000
                        frames = wf.readframes(wf.getnframes())
                    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
                    if samples.size > 0:
                        win = max(1, int(sr * 0.6))
                        dbs: list[float] = []
                        for ts in timestamps_sec:
                            center = int(ts * sr)
                            s = max(0, center - win // 2)
                            e = min(samples.size, center + win // 2)
                            seg = samples[s:e] if e > s else samples
                            rms = float(np.sqrt(np.mean(seg ** 2))) / 32768.0
                            # Map dBFS (-65..0) into classroom-friendly dB scale (32..92 dB)
                            db_fs = 20.0 * np.log10(max(rms, 1e-5))
                            mapped = max(32.0, min(95.0, 92.0 + db_fs * 0.9))
                            dbs.append(round(mapped, 1))
                        avg_db = round(sum(dbs) / len(dbs), 1)
                        return dbs, avg_db
            finally:
                wav_path.unlink(missing_ok=True)
        except Exception:
            pass

    # Fallback when ffmpeg/audio track is absent: gentle baseline around 46-54 dB
    dbs = [round(46.0 + ((i * 7) % 9) * 0.8, 1) for i in range(n)]
    return dbs, round(sum(dbs) / len(dbs), 1)


def encode_annotated_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float = 1.0) -> bool:
    """Stitch annotated frames into a playable MP4 file."""
    if not frames_bgr:
        return False
    h, w = frames_bgr[0].shape[:2]
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    out_fps = max(1.0, min(float(fps), 15.0))
    for codec in ("mp4v",):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (even_w, even_h))
        if writer.isOpened():
            for fr in frames_bgr:
                if fr.shape[1] != even_w or fr.shape[0] != even_h:
                    fr = cv2.resize(fr, (even_w, even_h))
                writer.write(fr)
            writer.release()
            if out_path.exists() and out_path.stat().st_size > 1000:
                return True
        else:
            writer.release()
    return False


class VideoAnalyzer:
    """Fast CPU-friendly classroom analyzer with YOLOv8, IoU tracking, expression reading, and teacher exclusion."""

    def __init__(
        self,
        model_name: str = "yolov8n-pose.pt",
        conf: float = 0.28,
        imgsz: int | None = None,
    ) -> None:
        self._model_name = model_name
        self._conf = conf
        self._imgsz = imgsz if imgsz is not None else int(os.getenv("YOLO_IMGSZ", "480"))
        self._front = os.getenv("CLASS_FRONT", "camera").strip().lower()
        self._poses: dict[tuple[int, int, int, int], Any] = {}
        self._mode = os.getenv("CLASS_MODE", "lesson").strip().lower()
        self._yolo = None
        self._active_model_label = f"{Path(model_name).stem}-iou"
        self.expression_estimator = ExpressionEstimator()

        self._hog = None
        if not _HAS_YOLO and hasattr(cv2, "HOGDescriptor"):
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self._face_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                self._face_cascade = cv2.CascadeClassifier(str(cascade_path))

    @property
    def backend_name(self) -> str:
        return self._active_model_label if _HAS_YOLO else "opencv-hog"

    @property
    def expression_backend(self) -> str:
        return self.expression_estimator.backend_name

    def _get_yolo(self):
        if self._yolo is None and _HAS_YOLO:
            weights = Path(__file__).resolve().parents[2] / Path(self._model_name).with_suffix(".onnx").name
            self._yolo = PoseModel(str(weights))
            self._active_model_label = f"{Path(self._model_name).stem}-iou"
        return self._yolo

    def _detect_people(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if _HAS_YOLO:
            model = self._get_yolo()
            found, kpts = model(frame, conf=self._conf, imgsz=self._imgsz)
            boxes: list[tuple[int, int, int, int]] = []
            self._poses = {}
            for b, k in zip(found, kpts):
                x1, y1, x2, y2 = map(int, b)
                if (x2 - x1) < 18 or (y2 - y1) < 18:
                    continue
                boxes.append((x1, y1, x2, y2))
                self._poses[(x1, y1, x2, y2)] = k
            return boxes

        if self._hog is None:
            return []
        h, w = frame.shape[:2]
        scale = min(1.0, 960 / max(w, 1))
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
        rects, _ = self._hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        inv = 1.0 / scale
        return [
            (int(x * inv), int(y * inv), int((x + rw) * inv), int((y + rh) * inv))
            for (x, y, rw, rh) in rects
        ]

    def _blur_faces(self, frame: np.ndarray) -> np.ndarray:
        if self._face_cascade is None:
            return frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        for (x, y, w, h) in faces:
            roi = frame[y : y + h, x : x + w]
            if roi.size > 0:
                frame[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (31, 31), 0)
        return frame

    def _zone_for_box(self, box: tuple[int, int, int, int], width: int) -> str:
        if width <= 0:
            return "center"
        cx = (box[0] + box[2]) / 2.0
        if cx < width / 3.0:
            return "left"
        if cx < (2.0 * width) / 3.0:
            return "center"
        return "right"

    def _is_teacher_candidate(
        self,
        box: tuple[int, int, int, int],
        all_boxes: list[tuple[int, int, int, int]],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        """Heuristic to flag likely standing/roaming instructors rather than seated students.

        Note: Standard person detectors cannot verify exact age; this relies on
        relative bounding-box height/area compared to the class median plus standing posture.
        """
        if len(all_boxes) < 4:
            return False
        heights = sorted(max(1, b[3] - b[1]) for b in all_boxes)
        areas = sorted(max(1, (b[2] - b[0]) * (b[3] - b[1])) for b in all_boxes)
        med_h = float(heights[len(heights) // 2])
        med_area = float(areas[len(areas) // 2])

        bw = max(1, box[2] - box[0])
        bh = max(1, box[3] - box[1])
        area = float(bw * bh)
        aspect = bh / float(bw)

        significantly_taller = bh > med_h * 1.48 and area > med_area * 2.0
        standing_tall_foreground = bh > frame_h * 0.55 and aspect > 2.1 and bh > med_h * 1.32
        return significantly_taller or standing_tall_foreground

    def _score_color_bgr(self, score: float) -> tuple[int, int, int]:
        if score >= 80:
            return (153, 211, 52)   # Emerald
        if score >= 65:
            return (248, 189, 56)   # Cyan
        return (36, 191, 251)       # Amber

    def _draw_modern_box(
        self,
        img: np.ndarray,
        bbox: tuple[int, int, int, int],
        label: str,
        score: float,
        muted: bool = False,
    ) -> None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = (148, 163, 184) if muted else self._score_color_bgr(score)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1 if muted else 2, cv2.LINE_AA)
        if not muted:
            tick = max(8, min(18, (x2 - x1) // 5, (y2 - y1) // 5))
            for (px, py, dx, dy) in [
                (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1),
            ]:
                cv2.line(img, (px, py), (px + dx * tick, py), color, 3, cv2.LINE_AA)
                cv2.line(img, (px, py), (px, py + dy * tick), color, 3, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.45
        (tw, th), _ = cv2.getTextSize(label, font, fs, 1)
        pad_x, pad_y = 5, 3
        by1 = max(0, y1 - th - pad_y * 2 - 2)
        by2 = by1 + th + pad_y * 2
        bx2 = min(w - 1, x1 + tw + pad_x * 2)
        cv2.rectangle(img, (x1, by1), (bx2, by2), (17, 24, 39), -1)
        cv2.rectangle(img, (x1, by1), (bx2, by2), color, 1, cv2.LINE_AA)
        cv2.putText(img, label, (x1 + pad_x, by2 - pad_y - 1), font, fs, (255, 255, 255), 1, cv2.LINE_AA)

    def analyze_video(
        self,
        video_path: str | Path,
        sample_fps: float = 0.5,
        max_seconds: int = 120,
        blur_faces: bool = True,
        exclude_teachers: bool = True,
        progress_callback: Callable[[int, int, float, int], None] | None = None,
        video_output_path: Path | None = None,
    ) -> tuple[list[FrameAnalysis], list[StudentSummary], list[bytes], dict[str, Any]]:
        # One thread: each extra decoder thread holds its own full-size frames in RAM.
        cv2.setNumThreads(1)
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not cap.isOpened():
            raise ValueError("Could not open video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_step = max(1, int(round(fps / max(0.2, sample_fps))))
        max_frames = int(fps * max_seconds)
        effective_total = min(total_video_frames, max_frames) if total_video_frames > 0 else max_frames
        est_samples = max(1, effective_total // frame_step + 1)

        results: list[FrameAnalysis] = []
        annotated_frames_jpg: list[bytes] = []

        writer: cv2.VideoWriter | None = None
        out_size: tuple[int, int] | None = None
        out_fps = max(1.0, min(float(sample_fps * 2.0), 15.0))

        tracks: dict[int, _StudentTrack] = {}
        all_tracks: list[_StudentTrack] = []
        next_track_id = 1
        max_missing = 8
        total_excluded_events = 0
        expression_distribution: dict[str, int] = {}

        frame_idx = 0
        sample_idx = 0
        try:
            while frame_idx <= max_frames:
                if not cap.grab():
                    break
                if frame_idx % frame_step != 0:
                    frame_idx += 1
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if frame.shape[1] > 960:  # shrink early, not after all the processing
                    frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))

                h, w = frame.shape[:2]
                max_match_dist = max(90.0, w * 0.16)

                boxes = self._detect_people(frame)

                # Read facial expressions BEFORE blurring faces
                used_tracks: set[int] = set()
                assigned: list[tuple[_StudentTrack, tuple[int, int, int, int], bool]] = []

                for box in boxes:
                    c = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
                    best_tid: int | None = None
                    best_score = -1.0
                    for tid, cand in tracks.items():
                        if tid in used_tracks:
                            continue
                        iou_val = _iou(box, cand.bbox)
                        dist = hypot(c[0] - cand.centroid[0], c[1] - cand.centroid[1])
                        if iou_val >= 0.25 or dist < max_match_dist:
                            score = iou_val * 2.0 + max(0.0, 1.0 - dist / max_match_dist)
                            if score > best_score:
                                best_score = score
                                best_tid = tid

                    if best_tid is not None:
                        tr = tracks[best_tid]
                        tr.centroid = c
                        tr.centroids.append(c)
                        tr.bbox = box
                        tr.heights.append(max(1, box[3] - box[1]))
                        tr.last_seen_frame = sample_idx
                        tr.missing_count = 0
                        used_tracks.add(tr.numeric_id)
                    else:
                        tr = _StudentTrack(next_track_id, c, box, sample_idx)
                        next_track_id += 1
                        tracks[tr.numeric_id] = tr
                        all_tracks.append(tr)
                        used_tracks.add(tr.numeric_id)

                    is_teacher = exclude_teachers and self._is_teacher_candidate(box, boxes, w, h)
                    tr.total_votes += 1
                    if is_teacher:
                        tr.teacher_votes += 1
                    if exclude_teachers and not is_teacher and len(tr.centroids) >= 4:
                        xs = [pt[0] for pt in tr.centroids]
                        if (max(xs) - min(xs)) > w * 0.35:
                            is_teacher = True
                            tr.teacher_votes += 1

                    assigned.append((tr, box, is_teacher))

                for tid in list(tracks.keys()):
                    if tid not in used_tracks:
                        tracks[tid].missing_count += 1
                        if tracks[tid].missing_count > max_missing:
                            del tracks[tid]

                annotated = self._blur_faces(frame.copy()) if blur_faces else frame.copy()
                frame_students: list[StudentFrameSnapshot] = []
                zones = {"left": 0, "center": 0, "right": 0}
                frame_expr_counts: dict[str, int] = {}
                frame_excluded = 0

                for tr, box, is_teacher in assigned:
                    x1, y1, x2, y2 = box
                    cx1, cy1 = max(0, x1), max(0, y1)
                    cx2, cy2 = min(w, x2), min(h, y2)

                    if is_teacher:
                        frame_excluded += 1
                        total_excluded_events += 1
                        self._draw_modern_box(annotated, (cx1, cy1, cx2, cy2), "STAFF (EXCL.)", 0.0, muted=True)
                        continue

                    roi_bgr = frame[cy1:cy2, cx1:cx2]
                    expr_label, expr_conf = self.expression_estimator.estimate_from_roi(roi_bgr)
                    frame_expr_counts[expr_label] = frame_expr_counts.get(expr_label, 0) + 1
                    expression_distribution[expr_label] = expression_distribution.get(expr_label, 0) + 1

                    pose = score_pose(self._poses.get(box), self._front, self._mode)
                    if pose is None and tr.ema_attention is None:
                        eng, att, overall, st = 0.0, 0.0, 0.0, "unknown"
                    else:
                        if pose is None:
                            pose = tr.ema_attention
                        # One signal only: engagement and attention are the same estimate.
                        eng, att, overall = tr.smooth(pose, pose)
                        st = "focused" if overall >= 75 else "engaged" if overall >= 55 else "distracted"
                    zone = self._zone_for_box(box, w)
                    zones[zone] += 1

                    if st != "unknown":
                        tr.engagements.append(eng)
                        tr.attentions.append(att)
                        tr.statuses.append(st)
                    tr.expressions.append(expr_label)
                    tr.zones.append(zone)

                    snap = StudentFrameSnapshot(
                        student_id=tr.student_id,
                        label=tr.label,
                        bbox=[cx1, cy1, cx2, cy2],
                        zone=zone,
                        engagement_score=eng,
                        attention_score=att,
                        overall_score=overall,
                        status=st,
                        expression=expr_label,
                        expression_confidence=expr_conf,
                        is_teacher_candidate=False,
                    )
                    frame_students.append(snap)
                    tag_text = f"{tr.student_id} ?" if st == "unknown" else f"{tr.student_id} {overall:.0f}% {st}"
                    self._draw_modern_box(annotated, (cx1, cy1, cx2, cy2), tag_text, overall)

                frame_students.sort(key=lambda s: int(s.student_id[1:]))
                if frame_students:
                    scored = [s for s in frame_students if s.status != "unknown"]
                    n = max(1, len(scored))
                    f_eng = round(sum(s.engagement_score for s in scored) / n, 1)
                    f_att = round(sum(s.attention_score for s in scored) / n, 1)
                    f_cls = round(sum(s.overall_score for s in scored) / n, 1)
                    counts: dict[str, int] = {}
                    for s in frame_students:
                        counts[s.status] = counts.get(s.status, 0) + 1
                    dom = max(counts, key=counts.get)
                    dom_expr = max(frame_expr_counts, key=frame_expr_counts.get) if frame_expr_counts else "unknown"
                else:
                    f_eng = 0.0
                    f_att = 0.0
                    f_cls = 0.0
                    dom = "empty"
                    dom_expr = "unknown"

                ts_sec = round(frame_idx / fps, 2)
                results.append(
                    FrameAnalysis(
                        frame_index=sample_idx,
                        timestamp_sec=ts_sec,
                        headcount=len(frame_students),
                        excluded_count=frame_excluded,
                        zone_occupancy=zones,
                        engagement_score=f_eng,
                        attention_score=f_att,
                        class_score=f_cls,
                        dominant_activity=dom,
                        dominant_expression=dom_expr,
                        detector=self.backend_name,
                        students=frame_students,
                        frame_url=f"/api/v1/analyze/frame/{sample_idx}.jpg",
                    )
                )

                if w > 960:
                    sc = 960 / float(w)
                    annotated = cv2.resize(annotated, (960, int(h * sc)))

                if video_output_path is not None:
                    if writer is None:
                        ah, aw = annotated.shape[:2]
                        even_w = aw - (aw % 2)
                        even_h = ah - (ah % 2)
                        out_size = (even_w, even_h)
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(video_output_path), fourcc, out_fps, out_size)
                    if writer.isOpened() and out_size is not None:
                        frame_to_write = (
                            cv2.resize(annotated, out_size)
                            if (annotated.shape[1], annotated.shape[0]) != out_size
                            else annotated
                        )
                        writer.write(frame_to_write)

                ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    annotated_frames_jpg.append(buf.tobytes())

                print(
                    f"[ClassVision] [{sample_idx + 1}/{est_samples}] {ts_sec:.1f}s "
                    f"— {len(frame_students)} students, {frame_excluded} excluded, expr={dom_expr}",
                    flush=True,
                )
                if progress_callback is not None:
                    progress_callback(sample_idx + 1, max(est_samples, sample_idx + 1), ts_sec, len(frame_students))

                sample_idx += 1
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            gc.collect()

        if video_output_path is not None and video_output_path.exists() and video_output_path.stat().st_size > 1000:
            import shutil
            import subprocess

            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                h264_tmp = video_output_path.with_suffix(".h264.mp4")
                try:
                    proc = subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-threads", "1", "-i", str(video_output_path),
                            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(h264_tmp),
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=60,
                    )
                    if proc.returncode == 0 and h264_tmp.exists() and h264_tmp.stat().st_size > 1000:
                        h264_tmp.replace(video_output_path)
                    else:
                        h264_tmp.unlink(missing_ok=True)
                except Exception:
                    h264_tmp.unlink(missing_ok=True)

        video_saved = bool(
            video_output_path is not None
            and video_output_path.exists()
            and video_output_path.stat().st_size > 1000
        )

        roster: list[StudentSummary] = []
        excluded_tracks_count = 0
        for tr in all_tracks:
            if tr.total_votes > 0 and (tr.teacher_votes / float(tr.total_votes)) > 0.5:
                excluded_tracks_count += 1
                continue
            # One- or two-frame tracks are usually duplicates or false detections.
            if len(tr.engagements) < min(3, len(results)):
                continue
            avg_e = round(sum(tr.engagements) / len(tr.engagements), 1)
            avg_a = round(sum(tr.attentions) / len(tr.attentions), 1)
            ov = round(avg_e * 0.55 + avg_a * 0.45, 1)
            st_counts: dict[str, int] = {}
            for s in tr.statuses:
                st_counts[s] = st_counts.get(s, 0) + 1
            dom_st = max(st_counts, key=st_counts.get)
            ex_counts: dict[str, int] = {}
            for ex in tr.expressions:
                ex_counts[ex] = ex_counts.get(ex, 0) + 1
            dom_ex = max(ex_counts, key=ex_counts.get) if ex_counts else "unknown"
            z_counts: dict[str, int] = {}
            for z in tr.zones:
                z_counts[z] = z_counts.get(z, 0) + 1
            dom_z = max(z_counts, key=z_counts.get)
            roster.append(
                StudentSummary(
                    student_id=tr.student_id,
                    label=tr.label,
                    avg_engagement=avg_e,
                    avg_attention=avg_a,
                    overall_score=ov,
                    frames_seen=len(tr.engagements),
                    dominant_status=dom_st,
                    dominant_expression=dom_ex,
                    zone=dom_z,
                    last_bbox=list(tr.bbox),
                )
            )

        roster.sort(key=lambda r: r.overall_score, reverse=True)
        dom_overall_expr = max(expression_distribution, key=expression_distribution.get) if expression_distribution else "unknown"
        meta = {
            "expression_backend": self.expression_backend,
            "expression_distribution": expression_distribution,
            "dominant_expression": dom_overall_expr,
            "excluded_teachers_count": excluded_tracks_count,
            "excluded_frame_events": total_excluded_events,
            "exclude_teachers_enabled": exclude_teachers,
            "annotated_video_saved": video_saved,
        }
        return results, roster, annotated_frames_jpg, meta