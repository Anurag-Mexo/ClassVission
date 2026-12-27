"""FastAPI ASGI application for the ClassVision AI Edge Service (Live Mode only).

Run with:
    uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
"""

from __future__ import annotations
import shutil
import os

from contextlib import asynccontextmanager
import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import __version__
from app.core.config import load_settings
from app.core.models import (
    AlertCategory,
    AlertRecord,
    AlertSeverity,
    CameraDevice,
    Classroom,
    ClassSession,
    DashboardSummary,
    LoginRequest,
    LoginResponse,
    ObservationEvent,
    PasswordChangeRequest,
    UserPublic,
    ZoneOccupancy,
)
from app.core.security import issue_token
from app.demo_server import EdgeRuntime
from app.services.clip_storage import ClipStorage
from app.services.report_generator import build_csv_report, build_html_report, build_json_report
from app.services.video_analyzer import VideoAnalyzer

runtime: EdgeRuntime | None = None
# Only one analysis at a time; extra jobs wait instead of multiplying memory use.
analysis_lock = threading.Lock()
analyzer = VideoAnalyzer()

live_state: dict[str, Any] = {
    "frames_jpg": [],
    "last_analysis": None,
    "last_classroom_id": 1,
    "last_clip_id": None,
    "run_id": 0,
}

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

class SettingsUpdateRequest(BaseModel):
    blur_faces: bool | None = None
    store_raw_video: bool | None = None


def get_runtime() -> EdgeRuntime:
    global runtime
    if runtime is None:
        settings = replace(load_settings(), demo_mode=False)
        runtime = EdgeRuntime(settings=settings)
    return runtime


def get_current_claims(
    authorization: str | None = Header(default=None),
    rt: EdgeRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    claims = rt.authenticate_header(authorization)
    if claims is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Valid bearer token required.")
    return claims

def _candidate_video_dirs() -> list[Path]:
    here = Path(__file__).resolve()
    candidates: list[Path] = []
    env_dir = os.getenv("CLASSROOM_VIDEOS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        here.parent.parent / "Classroom_videos",        # /app/Classroom_videos (Docker)
        here.parent.parent.parent / "Classroom_videos", # repo root (local dev)
        Path("/Classroom_videos"),
    ])
    return candidates

@asynccontextmanager
async def lifespan(app: FastAPI):
    rt = get_runtime()
    clip_storage.restore_seed_clips(Path(__file__).resolve().parent.parent / "seed_clips")
    rt.store.reconcile_clips_from_disk(clip_storage)
    rt.store.fail_interrupted_jobs()
    try:
        yield
    finally:
        rt.close()


app = FastAPI(
    title="ClassVision AI Edge Service",
    version=__version__,
    description="Live privacy-preserving classroom analytics with per-student scoring.",
    lifespan=lifespan,
)


@app.middleware("http")
async def collapse_duplicate_slashes(request, call_next):
    path = request.scope.get("path", "")
    while "//" in path:
        path = path.replace("//", "/")
    request.scope["path"] = path
    return await call_next(request)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "classvision-edge",
        "version": __version__,
        "mode": "live",
        "server_flavor": "fastapi",
        "video_detector": analyzer.backend_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/status", tags=["system"])
def service_status(rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    return {
        "mode": "live",
        "app_env": rt.settings.app_env,
        "counts": rt.store.table_counts(),
        "hardware": rt.hardware_adapter.capabilities(),
        "video_detector": analyzer.backend_name,
        "has_live_video": bool(live_state["frames_jpg"]),
        "privacy": {
            "blur_faces": rt.settings.privacy_blur_faces,
            "store_raw_video": rt.settings.privacy_store_raw_video,
        },
    }


@app.get("/api/v1/settings", tags=["system"])
def get_ui_settings(rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    return {
        "mode": "live",
        "blur_faces": rt.settings.privacy_blur_faces,
        "store_raw_video": rt.settings.privacy_store_raw_video,
        "video_detector": analyzer.backend_name,
        "has_live_frame": bool(live_state["frames_jpg"]),
    }


@app.post("/api/v1/settings", tags=["system"])
def update_ui_settings(payload: SettingsUpdateRequest, rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    updates = {}
    if payload.blur_faces is not None:
        updates["privacy_blur_faces"] = payload.blur_faces
    if payload.store_raw_video is not None:
        updates["privacy_store_raw_video"] = payload.store_raw_video
    if updates:
        rt.settings = replace(rt.settings, **updates)
    return {
        "mode": "live",
        "blur_faces": rt.settings.privacy_blur_faces,
        "store_raw_video": rt.settings.privacy_store_raw_video,
        "video_detector": analyzer.backend_name,
        "has_live_frame": bool(live_state["frames_jpg"]),
    }


@app.post("/api/v1/auth/login", response_model=LoginResponse, tags=["auth"])
def login(payload: LoginRequest, rt: EdgeRuntime = Depends(get_runtime)) -> LoginResponse:
    user = rt.store.authenticate_user(payload.email, payload.password)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
    token, exp = issue_token(
        {"sub": str(user.id), "email": user.email, "role": user.role.value},
        secret=rt.settings.token_secret,
        ttl_seconds=rt.settings.token_ttl_seconds,
    )
    return LoginResponse(
        access_token=token,
        expires_at=datetime.fromtimestamp(exp, tz=timezone.utc),
        user=user,
        demo_mode=False,
    )


@app.get("/api/v1/auth/me", response_model=UserPublic, tags=["auth"])
def me(claims: dict[str, Any] = Depends(get_current_claims), rt: EdgeRuntime = Depends(get_runtime)) -> UserPublic:
    user = rt.store.get_user_by_id(int(claims["sub"]))
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return user


@app.post("/api/v1/auth/change-password", tags=["auth"])
def change_password(
    payload: PasswordChangeRequest,
    claims: dict[str, Any] = Depends(get_current_claims),
    rt: EdgeRuntime = Depends(get_runtime),
) -> dict[str, str]:
    ok = rt.store.change_password(int(claims["sub"]), payload.current_password, payload.new_password)
    if not ok:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Current password is incorrect.")
    return {"status": "password_updated"}


@app.post("/api/v1/analyze/video", tags=["live-video"])
async def analyze_uploaded_video(
    file: UploadFile = File(...),
    classroom_id: int = Form(default=1),
    sample_fps: float = Form(default=0.5),
    max_seconds: int = Form(default=120),
    exclude_teachers: bool = Form(default=True),
    title: str = Form(default=""),
    subject: str = Form(default=""),
    instructor_name: str = Form(default=""),
    tags: str = Form(default=""),
    notes: str = Form(default=""),
    rt: EdgeRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    filename = file.filename or "clip.mp4"
    suffix = Path(filename).suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported video format.")

    clamped_fps = max(0.2, min(sample_fps, 5.0))
    clamped_max = max(1, min(max_seconds, 600))

    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
        return _run_analysis_and_persist(
            rt=rt,
            tmp_path=tmp_path,
            filename=filename,
            classroom_id=classroom_id,
            sample_fps=clamped_fps,
            max_seconds=clamped_max,
            exclude_teachers=exclude_teachers,
            title=title,
            subject=subject,
            instructor_name=instructor_name,
            tags_csv=tags,
            notes=notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)




class ClipUpdateRequest(BaseModel):
    title: str | None = None
    subject: str | None = None
    instructor_name: str | None = None
    notes: str | None = None
    tags: list[str] | None = None


clip_storage = ClipStorage(Path(__file__).resolve().parent.parent / "data" / "clips")

def _parse_tags_csv(raw: str) -> list[str]:
    return [t.strip() for t in (raw or "").split(",") if t.strip()]

def _move_across_devices(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        src.replace(dst)
    except OSError as exc:
        if exc.errno != 18:
            raise
        shutil.copy2(src, dst)
        src.unlink(missing_ok=True)

def _run_analysis_and_persist(**kwargs: Any) -> dict[str, Any]:
    with analysis_lock:
        return _analyze_and_persist(**kwargs)


def _analyze_and_persist(
    *,
    rt: EdgeRuntime,
    tmp_path: Path,
    filename: str,
    classroom_id: int,
    sample_fps: float,
    max_seconds: int,
    exclude_teachers: bool,
    title: str = "",
    subject: str = "",
    instructor_name: str = "",
    tags_csv: str = "",
    notes: str = "",
    job_id: str | None = None,
) -> dict[str, Any]:
    import time
    t0 = time.monotonic()

    def _on_progress(curr: int, total: int, ts_sec: float, headcount: int) -> None:
        if not job_id:
            return
        pct = round(min(99.0, (curr / max(1, total)) * 100.0), 1)
        elapsed = max(0.01, time.monotonic() - t0)
        rate = curr / elapsed
        eta = round(max(0.0, (total - curr) / rate), 1) if rate > 0 else None
        rt.store.update_job(
            job_id,
            status="running",
            progress_pct=pct,
            current_frame=curr,
            total_frames=total,
            eta_sec=eta,
            stage=f"analyzing ({ts_sec:.1f}s, {headcount} students)",
        )

    if job_id:
        rt.store.update_job(job_id, status="running", stage="initializing model")

    # Reserve a clip record ID after analysis so failed runs don't pollute library
    tmp_mp4 = tmp_path.with_suffix(".annotated.mp4")
    frames, roster, frames_jpg, meta = analyzer.analyze_video(
        tmp_path,
        sample_fps=sample_fps,
        max_seconds=max_seconds,
        blur_faces=rt.settings.privacy_blur_faces,
        exclude_teachers=exclude_teachers,
        progress_callback=_on_progress if job_id else None,
        video_output_path=tmp_mp4,
    )

    if not frames:
        raise ValueError("No frames could be analyzed.")

    occupied = [f for f in frames if f.headcount > 0]
    avg_headcount = round(sum(f.headcount for f in frames) / len(frames), 1)
    peak_headcount = max(f.headcount for f in frames)
    scored_frames = [f for f in occupied if any(s.status != "unknown" for s in f.students)]
    if scored_frames:
        avg_engagement = round(sum(f.engagement_score for f in scored_frames) / len(scored_frames), 1)
        avg_attention = round(sum(f.attention_score for f in scored_frames) / len(scored_frames), 1)
        class_score = round(sum(f.class_score for f in scored_frames) / len(scored_frames), 1)
    else:
        avg_engagement = 0.0
        avg_attention = 0.0
        class_score = 0.0

    has_video = tmp_mp4.exists() and tmp_mp4.stat().st_size > 1000
    clip = rt.store.create_clip(
        classroom_id=classroom_id,
        filename=filename,
        title=title,
        subject=subject,
        instructor_name=instructor_name,
        notes=notes,
        tags=_parse_tags_csv(tags_csv),
        detector=analyzer.backend_name,
        expression_backend=meta["expression_backend"],
        dominant_expression=meta["dominant_expression"],
        excluded_teachers_count=meta["excluded_teachers_count"],
        sample_fps=sample_fps,
        duration_sec=frames[-1].timestamp_sec,
        frames_analyzed=len(frames),
        avg_headcount=avg_headcount,
        peak_headcount=peak_headcount,
        avg_engagement_score=avg_engagement,
        avg_attention_score=avg_attention,
        class_score=class_score,
        has_video=has_video,
    )
    clip_id = int(clip["id"])

    if frames_jpg:
        clip_storage.save_thumbnail(clip_id, frames_jpg[0])
        for idx, jpg in enumerate(frames_jpg):
            clip_storage.save_frame(clip_id, idx, jpg)
    if has_video:
        _move_across_devices(tmp_mp4, clip_storage.video_path(clip_id))
    elif tmp_mp4.exists():
        tmp_mp4.unlink(missing_ok=True)
    if rt.settings.privacy_store_raw_video and tmp_path.exists():
        clip_storage.save_original_video(clip_id, tmp_path, suffix=tmp_path.suffix or ".mp4")

    live_state["run_id"] += 1
    run_id = live_state["run_id"]
    from app.services.video_analyzer import estimate_video_loudness_timeline
    ts_list = [float(f.timestamp_sec) for f in frames]
    loudness_series, avg_loudness_db = estimate_video_loudness_timeline(tmp_path, ts_list)
    peak_loudness_db = max(loudness_series) if loudness_series else avg_loudness_db
    timeline_dicts = []
    for i, f in enumerate(frames):
        d = f.to_dict()
        ldb = loudness_series[i] if i < len(loudness_series) else avg_loudness_db
        d["loudness_db"] = ldb
        d["frame_url"] = f"/api/v1/clips/{clip_id}/frame/{f.frame_index}.jpg?r={run_id}"
        timeline_dicts.append(d)

    summary = {
        "mode": "live",
        "run_id": run_id,
        "clip_id": clip_id,
        "filename": filename,
        "title": clip["title"],
        "tags": clip["tags"],
        "classroom_id": classroom_id,
        "subject": subject,
        "instructor_name": instructor_name,
        "notes": notes,
        "is_featured": clip.get("is_featured", False),
        "created_at": clip.get("created_at"),
        "detector": analyzer.backend_name,
        "expression_backend": meta["expression_backend"],
        "dominant_expression": meta["dominant_expression"],
        "expression_distribution": meta["expression_distribution"],
        "excluded_teachers_count": meta["excluded_teachers_count"],
        "exclude_teachers_enabled": exclude_teachers,
        "sample_fps": sample_fps,
        "duration_sec": frames[-1].timestamp_sec,
        "frames_analyzed": len(frames),
        "occupied_frames": len(occupied),
        "detection_coverage_pct": round((len(occupied) / len(frames)) * 100.0, 1),
        "avg_headcount": avg_headcount,
        "peak_headcount": peak_headcount,
        "avg_loudness_db": avg_loudness_db,
        "peak_loudness_db": peak_loudness_db,
        "loudness_timeline": loudness_series,
        "avg_engagement_score": avg_engagement,
        "avg_attention_score": avg_attention,
        "class_score": class_score,
        "students_tracked": len(roster),
        "students": [s.to_dict() for s in roster],
        "timeline": timeline_dicts,
        "thumbnail_url": clip["thumbnail_url"],
        "video_url": clip["video_url"],
    }
    clip_storage.save_analysis(clip_id, summary)

    live_state["frames_jpg"] = frames_jpg
    live_state["last_analysis"] = summary
    live_state["last_classroom_id"] = classroom_id
    live_state["last_clip_id"] = clip_id

    # Persist observations and alerts into SQLite so Dashboard/Alerts update live
    room_id, cam_id, sess_id = rt.store.ensure_live_room(classroom_id)
    for f in occupied:
        total_z = max(1, sum(f.zone_occupancy.values()))
        zone_occ = ZoneOccupancy(
            front=round(f.zone_occupancy.get("left", 0) / total_z, 2),
            middle=round(f.zone_occupancy.get("center", 0) / total_z, 2),
            back=round(f.zone_occupancy.get("right", 0) / total_z, 2),
        )
        rt.store.add_observation(
            ObservationEvent(
                session_id=sess_id,
                classroom_id=room_id,
                camera_id=cam_id,
                headcount=f.headcount,
                engagement_score=f.engagement_score,
                attention_score=f.attention_score,
                posture_score=round(f.class_score * 0.95, 1),
                participation_events=0,
                hand_raises=0,
                noise_level_db=float(timeline_dicts[frames.index(f)].get("loudness_db", avg_loudness_db)),
                dominant_activity=f.dominant_activity,
                zone_occupancy=zone_occ,
                is_simulated=False,
                inference_engine=analyzer.backend_name,
                privacy_anonymized=rt.settings.privacy_blur_faces,
                metadata={
                    "clip_id": clip_id,
                    "filename": filename,
                    "frame_index": f.frame_index,
                    "expression": f.dominant_expression,
                },
            )
        )

    if occupied and avg_engagement < 60.0:
        rt.store.add_alert(
            AlertRecord(
                classroom_id=room_id,
                session_id=sess_id,
                severity=AlertSeverity.WARNING,
                category=AlertCategory.LOW_ENGAGEMENT,
                title=f"Low Engagement ({avg_engagement:.1f}%)",
                message=f"Clip '{clip['title']}' averaged {avg_engagement:.1f}% engagement across {len(occupied)} occupied frames.",
                is_simulated=False,
            )
        )
    if peak_headcount >= 35:
        rt.store.add_alert(
            AlertRecord(
                classroom_id=room_id,
                session_id=sess_id,
                severity=AlertSeverity.INFO,
                category=AlertCategory.CROWDING,
                title=f"High Occupancy ({peak_headcount} detected)",
                message=f"Peak student headcount reached {peak_headcount} in '{clip['title']}'.",
                is_simulated=False,
            )
        )

    if job_id:
        rt.store.update_job(
            job_id,
            status="completed",
            progress_pct=100.0,
            current_frame=len(frames),
            total_frames=len(frames),
            eta_sec=0.0,
            stage="completed",
            clip_id=clip_id,
        )

    return summary


@app.post("/api/v1/analyze/jobs", tags=["jobs"])
async def start_analysis_job(
    file: UploadFile = File(...),
    classroom_id: int = Form(default=1),
    sample_fps: float = Form(default=0.5),
    max_seconds: int = Form(default=120),
    exclude_teachers: bool = Form(default=True),
    title: str = Form(default=""),
    subject: str = Form(default=""),
    instructor_name: str = Form(default=""),
    tags: str = Form(default=""),
    notes: str = Form(default=""),
    rt: EdgeRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    import threading
    import uuid

    filename = file.filename or "clip.mp4"
    suffix = Path(filename).suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported video format.")

    clamped_fps = max(0.2, min(sample_fps, 5.0))
    clamped_max = max(1, min(max_seconds, 600))

    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            tmp.write(chunk)
    await file.close()

    job_id = str(uuid.uuid4())
    job = rt.store.create_job(job_id, filename=filename, classroom_id=classroom_id)

    def _worker() -> None:
        try:
            _run_analysis_and_persist(
                rt=rt,
                tmp_path=tmp_path,
                filename=filename,
                classroom_id=classroom_id,
                sample_fps=clamped_fps,
                max_seconds=clamped_max,
                exclude_teachers=exclude_teachers,
                title=title,
                subject=subject,
                instructor_name=instructor_name,
                tags_csv=tags,
                notes=notes,
                job_id=job_id,
            )
        except Exception as exc:
            rt.store.update_job(job_id, status="failed", stage="failed", error=str(exc))
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    threading.Thread(target=_worker, daemon=True).start()
    return job


@app.get("/api/v1/jobs", tags=["jobs"])
def list_analysis_jobs(limit: int = Query(default=30, ge=1, le=100), rt: EdgeRuntime = Depends(get_runtime)) -> list[dict[str, Any]]:
    return rt.store.list_jobs(limit=limit)


@app.get("/api/v1/jobs/{job_id}", tags=["jobs"])
def get_analysis_job(job_id: str, rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    job = rt.store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job


@app.get("/api/v1/clips", tags=["clips"])
def list_clips(
    tag: str | None = Query(default=None),
    q: str | None = Query(default=None),
    classroom_id: int | None = Query(default=None),
    featured_only: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=200),
    rt: EdgeRuntime = Depends(get_runtime),
) -> list[dict[str, Any]]:
    return rt.store.list_clips(tag=tag, q=q, classroom_id=classroom_id, featured_only=featured_only, limit=limit)


@app.get("/api/v1/clips/preloaded-manifest", tags=["clips"])
def get_preloaded_manifest(rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    """Return curated/preloaded clips ready for Serverpod seeding & default showcase."""
    featured = rt.store.list_clips(featured_only=True, limit=50)
    all_clips = rt.store.list_clips(limit=50)
    picks = featured if featured else all_clips[:6]
    return {
        "serverpod_seed_ready": True,
        "count": len(picks),
        "clips": picks,
    }


@app.get("/api/v1/clips/{clip_id}", tags=["clips"])
def get_clip(clip_id: int, rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    clip = rt.store.get_clip(clip_id)
    if clip is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")
    analysis = clip_storage.load_analysis(clip_id)
    return {"clip": clip, "analysis": analysis}


@app.patch("/api/v1/clips/{clip_id}", tags=["clips"])
def update_clip(clip_id: int, payload: ClipUpdateRequest, rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    updated = rt.store.update_clip(
        clip_id,
        title=payload.title,
        subject=payload.subject,
        instructor_name=payload.instructor_name,
        notes=payload.notes,
        tags=payload.tags,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")
    return updated


@app.delete("/api/v1/clips/{clip_id}", tags=["clips"])
def delete_clip(clip_id: int, rt: EdgeRuntime = Depends(get_runtime)) -> dict[str, Any]:
    ok = rt.store.delete_clip(clip_id)
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")
    clip_storage.delete_clip(clip_id)
    return {"deleted": True, "clip_id": clip_id}


@app.get("/api/v1/clips/{clip_id}/thumbnail.jpg", tags=["clips"])
def get_clip_thumbnail(clip_id: int) -> Response:
    p = clip_storage.thumbnail_path(clip_id)
    if not p.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail not found.")
    return Response(content=p.read_bytes(), media_type="image/jpeg")


@app.get("/api/v1/clips/{clip_id}/frame/{frame_idx}.jpg", tags=["clips"])
def get_clip_frame(clip_id: int, frame_idx: int) -> Response:
    p = clip_storage.frame_path(clip_id, frame_idx)
    if not p.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frame not found.")
    return Response(content=p.read_bytes(), media_type="image/jpeg")


@app.get("/api/v1/clips/{clip_id}/video.mp4", tags=["clips"])
def get_clip_video(clip_id: int) -> FileResponse:
    p = clip_storage.video_path(clip_id)
    if not p.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Annotated video not found.")
    return FileResponse(path=p, media_type="video/mp4")


@app.get("/api/v1/clips/{clip_id}/report.csv", tags=["reports"])
def get_clip_report_csv(clip_id: int, rt: EdgeRuntime = Depends(get_runtime)) -> Response:
    clip = rt.store.get_clip(clip_id)
    if clip is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")
    csv_txt = build_csv_report(clip, clip_storage.load_analysis(clip_id))
    return Response(
        content=csv_txt,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="classvision_clip_{clip_id}.csv"'},
    )


@app.get("/api/v1/clips/{clip_id}/report.html", tags=["reports"])
def get_clip_report_html(clip_id: int, rt: EdgeRuntime = Depends(get_runtime)) -> Response:
    clip = rt.store.get_clip(clip_id)
    if clip is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")
    html_txt = build_html_report(clip, clip_storage.load_analysis(clip_id))
    return Response(content=html_txt, media_type="text/html; charset=utf-8")


@app.get("/api/v1/clips/{clip_id}/report.json", tags=["reports"])
def get_clip_report_json(clip_id: int, rt: EdgeRuntime = Depends(get_runtime)) -> Response:
    clip = rt.store.get_clip(clip_id)
    if clip is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")
    json_txt = build_json_report(clip, clip_storage.load_analysis(clip_id))
    return Response(
        content=json_txt,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="classvision_clip_{clip_id}.json"'},
    )


@app.get("/api/v1/analyze/latest.mp4", tags=["live-video"])
def get_latest_annotated_video() -> FileResponse:
    cid = live_state.get("last_clip_id")
    if not cid:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No annotated video available yet.")
    p = clip_storage.video_path(int(cid))
    if not p.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Annotated video not found.")
    return FileResponse(path=p, media_type="video/mp4")


@app.get("/api/v1/analyze/latest", tags=["live-video"])
def get_latest_analysis() -> dict[str, Any]:
    if live_state["last_analysis"] is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No live video analyzed yet.")
    return live_state["last_analysis"]


@app.get("/api/v1/analyze/frame/{frame_idx}.jpg", tags=["live-video"])
def get_analyzed_frame(frame_idx: int) -> Response:
    frames: list[bytes] = live_state["frames_jpg"]
    if not frames or frame_idx < 0 or frame_idx >= len(frames):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analyzed frame not found.")
    return Response(content=frames[frame_idx], media_type="image/jpeg")


@app.get("/api/v1/stream/frame.png", tags=["stream"])
def latest_live_frame() -> Response:
    frames: list[bytes] = live_state["frames_jpg"]
    if not frames:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No live frame analyzed yet.")
    return Response(content=frames[-1], media_type="image/jpeg")


@app.get("/api/v1/classrooms", response_model=list[Classroom], tags=["classrooms"])
def classrooms(rt: EdgeRuntime = Depends(get_runtime)) -> list[Classroom]:
    return rt.store.list_classrooms()


@app.get("/api/v1/cameras", response_model=list[CameraDevice], tags=["classrooms"])
def cameras(rt: EdgeRuntime = Depends(get_runtime)) -> list[CameraDevice]:
    return rt.store.list_cameras()


@app.get("/api/v1/sessions", response_model=list[ClassSession], tags=["sessions"])
def sessions(rt: EdgeRuntime = Depends(get_runtime)) -> list[ClassSession]:
    return rt.store.list_sessions()


@app.get("/api/v1/observations", response_model=list[ObservationEvent], tags=["observations"])
def observations(
    classroom_id: int | None = Query(default=None),
    limit: int = Query(default=40, ge=1, le=200),
    rt: EdgeRuntime = Depends(get_runtime),
) -> list[ObservationEvent]:
    return rt.store.list_observations(classroom_id=classroom_id, limit=limit)


@app.get("/api/v1/alerts", response_model=list[AlertRecord], tags=["alerts"])
def alerts(
    only_open: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    rt: EdgeRuntime = Depends(get_runtime),
) -> list[AlertRecord]:
    return rt.store.list_alerts(only_open=only_open, limit=limit)


@app.post("/api/v1/alerts/{alert_id}/acknowledge", response_model=AlertRecord, tags=["alerts"])
def acknowledge_alert(
    alert_id: int,
    authorization: str | None = Header(default=None),
    rt: EdgeRuntime = Depends(get_runtime),
) -> AlertRecord:
    claims = rt.authenticate_header(authorization)
    actor = str(claims["email"]) if claims else "operator@classvision.local"
    updated = rt.store.acknowledge_alert(alert_id, actor)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")
    return updated


@app.get("/api/v1/analytics/summary", response_model=DashboardSummary, tags=["analytics"])
def analytics_summary(rt: EdgeRuntime = Depends(get_runtime)) -> DashboardSummary:
    return rt.store.get_dashboard_summary()


DEFAULT_CLASSROOM_VIDEOS_DIR = (Path(__file__).resolve().parent.parent.parent / "Classroom_videos")


def _resolve_videos_dir(custom_dir: str | None = None) -> Path:
    if custom_dir and custom_dir.strip():
        return Path(custom_dir.strip()).expanduser().resolve()
    for candidate in _candidate_video_dirs():
        resolved = candidate.resolve()
        if resolved.is_dir():
            return resolved
    return (Path(__file__).resolve().parent.parent / "Classroom_videos").resolve()


@app.get("/api/v1/local-videos", tags=["clips"])
def list_local_videos(
    folder: str | None = Query(default=None),
) -> dict[str, Any]:
    target = _resolve_videos_dir(folder)
    if not target.exists() or not target.is_dir():
        return {"folder": str(target), "exists": False, "videos": []}
    files = []
    for p in sorted(target.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS:
            stat = p.stat()
            files.append({
                "filename": p.name,
                "size_bytes": stat.st_size,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified_at": stat.st_mtime,
            })
    return {"folder": str(target), "exists": True, "videos": files}


class LocalVideoAnalyzeRequest(BaseModel):
    filename: str
    folder: str | None = None
    classroom_id: int = 1
    sample_fps: float = 0.5
    max_seconds: int = 120
    exclude_teachers: bool = True
    title: str = ""
    subject: str = ""
    instructor_name: str = ""
    tags: str = ""
    notes: str = ""


@app.post("/api/v1/local-videos/analyze", tags=["jobs"])
def analyze_local_video_job(
    payload: LocalVideoAnalyzeRequest,
    rt: EdgeRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    import threading
    import uuid

    target_dir = _resolve_videos_dir(payload.folder)
    video_path = (target_dir / Path(payload.filename).name).resolve()
    if not video_path.exists() or not video_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Video not found: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported video format.")

    clamped_fps = max(0.2, min(payload.sample_fps, 5.0))
    clamped_max = max(1, min(payload.max_seconds, 600))

    job_id = str(uuid.uuid4())
    job = rt.store.create_job(job_id, filename=video_path.name, classroom_id=payload.classroom_id)

    def _worker() -> None:
        try:
            _run_analysis_and_persist(
                rt=rt,
                tmp_path=video_path,
                filename=video_path.name,
                classroom_id=payload.classroom_id,
                sample_fps=clamped_fps,
                max_seconds=clamped_max,
                exclude_teachers=payload.exclude_teachers,
                title=payload.title or video_path.stem,
                subject=payload.subject,
                instructor_name=payload.instructor_name,
                tags_csv=payload.tags,
                notes=payload.notes,
                job_id=job_id,
            )
        except Exception as exc:
            rt.store.update_job(job_id, status="failed", stage="failed", error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return job


class FeaturedClipRequest(BaseModel):
    is_featured: bool = True


@app.post("/api/v1/clips/{clip_id}/featured", tags=["clips"])
def set_clip_featured(
    clip_id: int,
    payload: FeaturedClipRequest,
    rt: EdgeRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    updated = rt.store.set_clip_featured(clip_id, payload.is_featured)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")
    return updated


@app.get("/api/v1/clips/featured/list", tags=["clips"])
def list_featured_clips(
    limit: int = Query(default=50, ge=1, le=200),
    rt: EdgeRuntime = Depends(get_runtime),
) -> list[dict[str, Any]]:
    return rt.store.list_clips(featured_only=True, limit=limit)