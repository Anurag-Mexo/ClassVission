"""SQLite-backed local store for the Edge Service with idempotent demo seeding."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.core.models import (
    AlertCategory,
    AlertRecord,
    AlertSeverity,
    CameraDevice,
    CameraStatus,
    Classroom,
    ClassroomSummary,
    ClassSession,
    DashboardSummary,
    ObservationEvent,
    SessionStatus,
    UserPublic,
    UserRole,
    ZoneOccupancy,
)
from app.core.security import hash_password, verify_password
from app.services.simulator import ClassroomSimulator

DEMO_USERS: list[tuple[str, str, str, UserRole, str]] = [
    ("admin@classvision.local", "AdminDemo!2026", "Dr. Maya Patel (Admin)", UserRole.ADMIN, "Administration"),
    ("principal@classvision.local", "PrincipalDemo!2026", "Prof. Arvind Rao", UserRole.PRINCIPAL, "Academic Affairs"),
    ("teacher@classvision.local", "TeacherDemo!2026", "Priya Sharma", UserRole.TEACHER, "Computer Science"),
    ("operator@classvision.local", "OperatorDemo!2026", "Rohan Verma", UserRole.OPERATOR, "Campus IT"),
]

class EdgeStore:
    """Thread-safe SQLite repository initialized automatically at startup."""

    def __init__(self, db_path: str, demo_mode: bool = True, seed: int = 20261226) -> None:
        self.db_path = db_path
        self.demo_mode = demo_mode
        self.simulator = ClassroomSimulator(seed=seed)
        self._lock = threading.RLock()

        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        self._migrate_schema()
        self.ensure_default_users()
        if self.demo_mode:
            self.seed_demo_data()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    department TEXT NOT NULL,
                    is_demo_account INTEGER NOT NULL DEFAULT 0,
                    must_change_password INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS classrooms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    building TEXT NOT NULL,
                    floor INTEGER NOT NULL,
                    capacity INTEGER NOT NULL,
                    privacy_zone_enabled INTEGER NOT NULL DEFAULT 1,
                    is_simulated INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS cameras (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    classroom_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'synthetic',
                    rtsp_endpoint_masked TEXT,
                    resolution TEXT NOT NULL DEFAULT '1280x720',
                    fps REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'simulated',
                    last_heartbeat_at TEXT NOT NULL,
                    FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    classroom_id INTEGER NOT NULL,
                    course_code TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    instructor_name TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    enrolled_count INTEGER NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    classroom_id INTEGER NOT NULL,
                    camera_id INTEGER NOT NULL,
                    observed_at TEXT NOT NULL,
                    headcount INTEGER NOT NULL,
                    engagement_score REAL NOT NULL,
                    attention_score REAL NOT NULL,
                    posture_score REAL NOT NULL,
                    participation_events INTEGER NOT NULL,
                    hand_raises INTEGER NOT NULL,
                    noise_level_db REAL NOT NULL,
                    dominant_activity TEXT NOT NULL,
                    zone_front REAL NOT NULL,
                    zone_middle REAL NOT NULL,
                    zone_back REAL NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 1,
                    inference_engine TEXT NOT NULL,
                    privacy_anonymized INTEGER NOT NULL DEFAULT 1,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE,
                    FOREIGN KEY (camera_id) REFERENCES cameras(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    classroom_id INTEGER NOT NULL,
                    session_id INTEGER,
                    severity TEXT NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    acknowledged_by TEXT,
                    created_at TEXT NOT NULL,
                    acknowledged_at TEXT,
                    is_simulated INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS clips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    classroom_id INTEGER NOT NULL DEFAULT 1,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    subject TEXT NOT NULL DEFAULT '',
                    instructor_name TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    detector TEXT NOT NULL,
                    expression_backend TEXT NOT NULL DEFAULT '',
                    dominant_expression TEXT NOT NULL DEFAULT 'unknown',
                    excluded_teachers_count INTEGER NOT NULL DEFAULT 0,
                    sample_fps REAL NOT NULL DEFAULT 0.5,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    frames_analyzed INTEGER NOT NULL DEFAULT 0,
                    avg_headcount REAL NOT NULL DEFAULT 0.0,
                    peak_headcount INTEGER NOT NULL DEFAULT 0,
                    avg_engagement_score REAL NOT NULL DEFAULT 0.0,
                    avg_attention_score REAL NOT NULL DEFAULT 0.0,
                    class_score REAL NOT NULL DEFAULT 0.0,
                    has_video INTEGER NOT NULL DEFAULT 0,
                    is_featured INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    classroom_id INTEGER NOT NULL DEFAULT 1,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    current_frame INTEGER NOT NULL DEFAULT 0,
                    total_frames INTEGER NOT NULL DEFAULT 0,
                    eta_sec REAL,
                    stage TEXT NOT NULL DEFAULT 'queued',
                    clip_id INTEGER,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )


    def _migrate_schema(self) -> None:
        with self._lock, self._conn:
            cols = [r[1] for r in self._conn.execute("PRAGMA table_info(clips)").fetchall()]
            if cols and "is_featured" not in cols:
                self._conn.execute("ALTER TABLE clips ADD COLUMN is_featured INTEGER NOT NULL DEFAULT 0;")


    def reconcile_clips_from_disk(self, clip_storage: Any) -> int:
        """Recover any analyzed clips present on disk (data/clips/<id>/analysis.json)
        whose SQLite row is missing after a DB swap or restart."""
        base = getattr(clip_storage, "base_dir", None)
        if base is None or not base.exists():
            return 0
        restored = 0
        for child in sorted(base.iterdir()):
            if not child.is_dir() or not child.name.isdigit():
                continue
            cid = int(child.name)
            analysis_file = child / "analysis.json"
            if not analysis_file.is_file():
                continue
            with self._lock:
                exists = self._conn.execute("SELECT 1 FROM clips WHERE id = ?", (cid,)).fetchone()
            if exists:
                continue
            try:
                data = json.loads(analysis_file.read_text(encoding="utf-8"))
                summary = data if isinstance(data, dict) else {}
                title = str(summary.get("title") or summary.get("filename") or f"Recovered Clip #{cid}")
                filename = str(summary.get("filename") or f"clip_{cid}.mp4")
                has_video = 1 if (child / "annotated.mp4").is_file() else 0
                now_iso = datetime.now(timezone.utc).isoformat()
                with self._lock, self._conn:
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO clips (
                            id, classroom_id, filename, title, subject, instructor_name,
                            notes, tags_json, detector, expression_backend, dominant_expression,
                            excluded_teachers_count, sample_fps, duration_sec, frames_analyzed,
                            avg_headcount, peak_headcount, avg_engagement_score, avg_attention_score,
                            class_score, has_video, is_featured, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cid,
                            int(summary.get("classroom_id", 1)),
                            filename,
                            title,
                            str(summary.get("subject", "")),
                            str(summary.get("instructor_name", "")),
                            str(summary.get("notes", "")),
                            json.dumps(summary.get("tags", [])),
                            str(summary.get("detector", "opencv")),
                            str(summary.get("expression_backend", "")),
                            str(summary.get("dominant_expression", "unknown")),
                            int(summary.get("excluded_teachers_count", 0)),
                            float(summary.get("sample_fps", 0.5)),
                            float(summary.get("duration_sec", 0.0)),
                            int(summary.get("frames_analyzed", len(summary.get("timeline", [])))),
                            float(summary.get("avg_headcount", 0.0)),
                            int(summary.get("peak_headcount", 0)),
                            float(summary.get("avg_engagement_score", 0.0)),
                            float(summary.get("avg_attention_score", 0.0)),
                            float(summary.get("class_score", 0.0)),
                            has_video,
                            1 if summary.get("is_featured") else 0,
                            str(summary.get("created_at", now_iso)),
                        ),
                    )
                restored += 1
            except Exception:
                continue
        return restored

    def ensure_default_users(self) -> None:
        """Idempotently ensure default login accounts exist without seeding simulated data."""
        now_iso = datetime.now(timezone.utc).isoformat()
        demo_flag = 1 if self.demo_mode else 0
        with self._lock, self._conn:
            for email, password, full_name, role, dept in DEMO_USERS:
                existing = self._conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO users (email, password_hash, full_name, role, department,
                                           is_demo_account, must_change_password, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (email, hash_password(password), full_name, role.value, dept, demo_flag, demo_flag, now_iso),
                    )

    def seed_demo_data(self, force_reset: bool = False) -> dict[str, int]:
        with self._lock, self._conn:
            if force_reset:
                self._conn.executescript(
                    "DELETE FROM alerts; DELETE FROM observations; DELETE FROM sessions; "
                    "DELETE FROM cameras; DELETE FROM classrooms;"
                )
                self.simulator.reset()

            now_iso = datetime.now(timezone.utc).isoformat()
            # Seed dev-only demo accounts idempotently
            for email, password, full_name, role, dept in DEMO_USERS:
                existing = self._conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO users (email, password_hash, full_name, role, department,
                                           is_demo_account, must_change_password, created_at)
                        VALUES (?, ?, ?, ?, ?, 1, 1, ?)
                        """,
                        (email, hash_password(password), full_name, role.value, dept, now_iso),
                    )

            existing_rooms = self._conn.execute("SELECT COUNT(*) FROM classrooms").fetchone()[0]
            if existing_rooms > 0:
                return self.table_counts()

            rooms = [
                ("CS-101", "Algorithms Studio", "Innovation Block", 1, 48),
                ("PHY-204", "Quantum Mechanics Lab", "Science Wing", 2, 36),
                ("HUM-112", "Seminar Room B", "Arts Pavilion", 1, 30),
                ("ENG-305", "Embedded Systems Hall", "Engineering Tower", 3, 60),
            ]
            room_ids: list[int] = []
            for code, name, building, floor, cap in rooms:
                cur = self._conn.execute(
                    """
                    INSERT INTO classrooms (code, name, building, floor, capacity, privacy_zone_enabled, is_simulated)
                    VALUES (?, ?, ?, ?, ?, 1, 1)
                    """,
                    (code, name, building, floor, cap),
                )
                room_ids.append(int(cur.lastrowid))

            camera_ids: list[int] = []
            for idx, rid in enumerate(room_ids, start=1):
                cur = self._conn.execute(
                    """
                    INSERT INTO cameras (classroom_id, name, source_type, rtsp_endpoint_masked, resolution, fps, status, last_heartbeat_at)
                    VALUES (?, ?, 'synthetic', NULL, '1280x720', 1.0, 'simulated', ?)
                    """,
                    (rid, f"SIM-CAM-0{idx} (Ceiling Wide)", now_iso),
                )
                camera_ids.append(int(cur.lastrowid))

            courses = [
                ("CS-301", "Data Structures & Algorithms", "Priya Sharma", 42, "balanced"),
                ("PHY-210", "Wave Optics & Photonics", "Dr. K. Nair", 31, "lecture"),
                ("HUM-104", "Critical Design Seminar", "Meera Joshi", 26, "discussion"),
                ("EE-402", "Microcontrollers Workshop", "Rohan Verma", 54, "low_engagement"),
            ]
            start_ts = datetime.now(timezone.utc) - timedelta(minutes=55)
            for rid, cid, (course_code, subject, instructor, enrolled, scenario) in zip(room_ids, camera_ids, courses):
                cur = self._conn.execute(
                    """
                    INSERT INTO sessions (classroom_id, course_code, subject, instructor_name,
                                          started_at, ended_at, status, enrolled_count, is_simulated)
                    VALUES (?, ?, ?, ?, ?, NULL, 'active', ?, 1)
                    """,
                    (rid, course_code, subject, instructor, start_ts.isoformat(), enrolled),
                )
                sid = int(cur.lastrowid)
                classroom = self.get_classroom(rid)
                camera = self.get_camera(cid)
                session = self.get_session(sid)
                assert classroom and camera and session
                obs_list, alert_list = self.simulator.generate_historical_series(
                    classroom=classroom,
                    camera=camera,
                    session=session,
                    points=8,
                    interval_minutes=7,
                    scenario=scenario,
                )
                for obs in obs_list:
                    self._insert_observation_locked(obs)
                for alert in alert_list:
                    self._insert_alert_locked(alert)

            return self.table_counts()

    def table_counts(self) -> dict[str, int]:
        with self._lock:
            return {
                tbl: int(self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                for tbl in ("users", "classrooms", "cameras", "sessions", "observations", "alerts")
            }

    # ---- Auth & Users ----
    def authenticate_user(self, email: str, password: str) -> UserPublic | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = LOWER(?)",
                (email.strip(),),
            ).fetchone()
            if row is None or not verify_password(password, row["password_hash"]):
                return None
            return self._row_to_user(row)

    def get_user_by_id(self, user_id: int) -> UserPublic | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return self._row_to_user(row) if row else None

    def change_password(self, user_id: int, current_password: str, new_password: str) -> bool:
        with self._lock, self._conn:
            row = self._conn.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None or not verify_password(current_password, row["password_hash"]):
                return False
            self._conn.execute(
                "UPDATE users SET password_hash = ?, must_change_password = 0 WHERE id = ?",
                (hash_password(new_password), user_id),
            )
            return True

    def list_demo_credentials_info(self) -> list[dict[str, str]]:
        if not self.demo_mode:
            return []
        return [
            {
                "role": role.value,
                "email": email,
                "full_name": full_name,
                "department": dept,
                "note": "Development-only account. Password change required before production use.",
            }
            for email, _, full_name, role, dept in DEMO_USERS
        ]

    # ---- Entities ----
    def list_classrooms(self) -> list[Classroom]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM classrooms ORDER BY id ASC").fetchall()
            return [
                Classroom(
                    id=r["id"],
                    code=r["code"],
                    name=r["name"],
                    building=r["building"],
                    floor=r["floor"],
                    capacity=r["capacity"],
                    privacy_zone_enabled=bool(r["privacy_zone_enabled"]),
                    is_simulated=bool(r["is_simulated"]),
                )
                for r in rows
            ]

    def get_classroom(self, classroom_id: int) -> Classroom | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM classrooms WHERE id = ?", (classroom_id,)).fetchone()
            if not r:
                return None
            return Classroom(
                id=r["id"],
                code=r["code"],
                name=r["name"],
                building=r["building"],
                floor=r["floor"],
                capacity=r["capacity"],
                privacy_zone_enabled=bool(r["privacy_zone_enabled"]),
                is_simulated=bool(r["is_simulated"]),
            )

    def list_cameras(self) -> list[CameraDevice]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM cameras ORDER BY id ASC").fetchall()
            return [self._row_to_camera(r) for r in rows]

    def get_camera(self, camera_id: int) -> CameraDevice | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM cameras WHERE id = ?", (camera_id,)).fetchone()
            return self._row_to_camera(r) if r else None

    def get_camera_for_classroom(self, classroom_id: int) -> CameraDevice | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM cameras WHERE classroom_id = ? ORDER BY id ASC LIMIT 1",
                (classroom_id,),
            ).fetchone()
            return self._row_to_camera(r) if r else None

    def list_sessions(self) -> list[ClassSession]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*, c.name AS classroom_name
                FROM sessions s
                JOIN classrooms c ON c.id = s.classroom_id
                ORDER BY s.id ASC
                """
            ).fetchall()
            return [self._row_to_session(r) for r in rows]

    def get_session(self, session_id: int) -> ClassSession | None:
        with self._lock:
            r = self._conn.execute(
                """
                SELECT s.*, c.name AS classroom_name
                FROM sessions s
                JOIN classrooms c ON c.id = s.classroom_id
                WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
            return self._row_to_session(r) if r else None

    def get_active_session_for_classroom(self, classroom_id: int) -> ClassSession | None:
        with self._lock:
            r = self._conn.execute(
                """
                SELECT s.*, c.name AS classroom_name
                FROM sessions s
                JOIN classrooms c ON c.id = s.classroom_id
                WHERE s.classroom_id = ? AND s.status = 'active'
                ORDER BY s.id DESC LIMIT 1
                """,
                (classroom_id,),
            ).fetchone()
            return self._row_to_session(r) if r else None


    def ensure_live_room(self, classroom_id: int = 1) -> tuple[int, int, int]:
        """Ensure a live (non-simulated) classroom, camera, and active session exist."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            row = self._conn.execute("SELECT id FROM classrooms WHERE id = ?", (classroom_id,)).fetchone()
            if not row:
                cur = self._conn.execute(
                    """
                    INSERT INTO classrooms (id, code, name, building, floor, capacity, privacy_zone_enabled, is_simulated)
                    VALUES (?, ?, ?, ?, ?, ?, 1, 0)
                    """,
                    (classroom_id, f"LIVE-{classroom_id}", f"Live Classroom {classroom_id}", "Main Building", 1, 40),
                )
                classroom_id = int(cur.lastrowid)

            cam = self._conn.execute(
                "SELECT id FROM cameras WHERE classroom_id = ? ORDER BY id ASC LIMIT 1",
                (classroom_id,),
            ).fetchone()
            if cam:
                camera_id = int(cam["id"])
                self._conn.execute(
                    "UPDATE cameras SET status = 'online', last_heartbeat_at = ? WHERE id = ?",
                    (now_iso, camera_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    INSERT INTO cameras (classroom_id, name, source_type, resolution, fps, status, last_heartbeat_at)
                    VALUES (?, ?, 'live_upload', '1280x720', 1.0, 'online', ?)
                    """,
                    (classroom_id, f"Cam LIVE-{classroom_id}", now_iso),
                )
                camera_id = int(cur.lastrowid)

            sess = self._conn.execute(
                "SELECT id FROM sessions WHERE classroom_id = ? AND status = 'active' ORDER BY id DESC LIMIT 1",
                (classroom_id,),
            ).fetchone()
            if sess:
                session_id = int(sess["id"])
            else:
                cur = self._conn.execute(
                    """
                    INSERT INTO sessions (classroom_id, course_code, subject, instructor_name, started_at, status, enrolled_count, is_simulated)
                    VALUES (?, 'LIVE-001', 'Live Video Analysis', 'ClassVision Edge', ?, 'active', 30, 0)
                    """,
                    (classroom_id, now_iso),
                )
                session_id = int(cur.lastrowid)

            return classroom_id, camera_id, session_id

    def add_observation(self, obs: ObservationEvent) -> ObservationEvent:
        with self._lock, self._conn:
            return self._insert_observation_locked(obs)

    def _insert_observation_locked(self, obs: ObservationEvent) -> ObservationEvent:
        cur = self._conn.execute(
            """
            INSERT INTO observations (
                session_id, classroom_id, camera_id, observed_at, headcount,
                engagement_score, attention_score, posture_score,
                participation_events, hand_raises, noise_level_db,
                dominant_activity, zone_front, zone_middle, zone_back,
                is_simulated, inference_engine, privacy_anonymized, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                obs.session_id,
                obs.classroom_id,
                obs.camera_id,
                obs.observed_at.isoformat(),
                obs.headcount,
                obs.engagement_score,
                obs.attention_score,
                obs.posture_score,
                obs.participation_events,
                obs.hand_raises,
                obs.noise_level_db,
                obs.dominant_activity,
                obs.zone_occupancy.front,
                obs.zone_occupancy.middle,
                obs.zone_occupancy.back,
                1 if obs.is_simulated else 0,
                obs.inference_engine,
                1 if obs.privacy_anonymized else 0,
                json.dumps(obs.metadata),
            ),
        )
        return obs.model_copy(update={"id": int(cur.lastrowid)})

    def list_observations(
        self,
        classroom_id: int | None = None,
        limit: int = 40,
    ) -> list[ObservationEvent]:
        safe_limit = max(1, min(200, int(limit)))
        with self._lock:
            if classroom_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM observations WHERE classroom_id = ? ORDER BY observed_at DESC, id DESC LIMIT ?",
                    (classroom_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM observations ORDER BY observed_at DESC, id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            return [self._row_to_observation(r) for r in rows]

    def add_alert(self, alert: AlertRecord) -> AlertRecord:
        with self._lock, self._conn:
            return self._insert_alert_locked(alert)

    def _insert_alert_locked(self, alert: AlertRecord) -> AlertRecord:
        cur = self._conn.execute(
            """
            INSERT INTO alerts (
                classroom_id, session_id, severity, category, title, message,
                acknowledged, acknowledged_by, created_at, acknowledged_at, is_simulated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert.classroom_id,
                alert.session_id,
                alert.severity.value,
                alert.category.value,
                alert.title,
                alert.message,
                1 if alert.acknowledged else 0,
                alert.acknowledged_by,
                alert.created_at.isoformat(),
                alert.acknowledged_at.isoformat() if alert.acknowledged_at else None,
                1 if alert.is_simulated else 0,
            ),
        )
        return alert.model_copy(update={"id": int(cur.lastrowid)})

    def list_alerts(self, only_open: bool = False, limit: int = 50) -> list[AlertRecord]:
        safe_limit = max(1, min(200, int(limit)))
        with self._lock:
            if only_open:
                rows = self._conn.execute(
                    "SELECT * FROM alerts WHERE acknowledged = 0 ORDER BY created_at DESC, id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM alerts ORDER BY created_at DESC, id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            return [self._row_to_alert(r) for r in rows]

    def acknowledge_alert(self, alert_id: int, actor_email: str) -> AlertRecord | None:
        with self._lock, self._conn:
            now_iso = datetime.now(timezone.utc).isoformat()
            cur = self._conn.execute(
                "UPDATE alerts SET acknowledged = 1, acknowledged_by = ?, acknowledged_at = ? WHERE id = ?",
                (actor_email, now_iso, alert_id),
            )
            if cur.rowcount == 0:
                return None
            r = self._conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(r) if r else None

    def simulate_observations(
        self,
        classroom_id: int | None = None,
        count: int = 1,
        scenario: str = "balanced",
    ) -> tuple[list[ObservationEvent], list[AlertRecord]]:
        target_rooms = (
            [self.get_classroom(classroom_id)] if classroom_id is not None else self.list_classrooms()
        )
        valid_rooms = [r for r in target_rooms if r is not None]
        if not valid_rooms:
            return [], []

        created_obs: list[ObservationEvent] = []
        created_alerts: list[AlertRecord] = []
        with self._lock, self._conn:
            for room in valid_rooms:
                cam = self.get_camera_for_classroom(room.id)
                sess = self.get_active_session_for_classroom(room.id)
                if not cam or not sess:
                    continue
                for _ in range(count):
                    obs, alert = self.simulator.generate_observation(
                        classroom=room,
                        camera=cam,
                        session=sess,
                        scenario=scenario,
                    )
                    created_obs.append(self._insert_observation_locked(obs))
                    if alert is not None:
                        created_alerts.append(self._insert_alert_locked(alert))
        return created_obs, created_alerts


    def create_clip(
        self,
        *,
        classroom_id: int,
        filename: str,
        title: str = "",
        subject: str = "",
        instructor_name: str = "",
        notes: str = "",
        tags: list[str] | None = None,
        detector: str,
        expression_backend: str = "",
        dominant_expression: str = "unknown",
        excluded_teachers_count: int = 0,
        sample_fps: float = 0.5,
        duration_sec: float = 0.0,
        frames_analyzed: int = 0,
        avg_headcount: float = 0.0,
        peak_headcount: int = 0,
        avg_engagement_score: float = 0.0,
        avg_attention_score: float = 0.0,
        class_score: float = 0.0,
        has_video: bool = False,
    ) -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_title = title.strip() or filename
        clean_tags = sorted({t.strip() for t in (tags or []) if t.strip()})
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO clips (
                    classroom_id, filename, title, subject, instructor_name, notes, tags_json,
                    detector, expression_backend, dominant_expression, excluded_teachers_count,
                    sample_fps, duration_sec, frames_analyzed, avg_headcount, peak_headcount,
                    avg_engagement_score, avg_attention_score, class_score, has_video, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    classroom_id, filename, clean_title, subject.strip(), instructor_name.strip(),
                    notes.strip(), json.dumps(clean_tags), detector, expression_backend,
                    dominant_expression, excluded_teachers_count, sample_fps, duration_sec,
                    frames_analyzed, avg_headcount, peak_headcount, avg_engagement_score,
                    avg_attention_score, class_score, int(has_video), now_iso,
                ),
            )
            clip_id = int(cur.lastrowid)
        return self.get_clip(clip_id) or {"id": clip_id}

    def _row_to_clip(self, r: sqlite3.Row) -> dict[str, Any]:
        clip_id = int(r["id"])
        try:
            tags = json.loads(r["tags_json"] or "[]")
        except Exception:
            tags = []
        return {
            "id": clip_id,
            "classroom_id": int(r["classroom_id"]),
            "filename": r["filename"],
            "title": r["title"],
            "subject": r["subject"],
            "instructor_name": r["instructor_name"],
            "notes": r["notes"],
            "tags": tags,
            "detector": r["detector"],
            "expression_backend": r["expression_backend"],
            "dominant_expression": r["dominant_expression"],
            "excluded_teachers_count": int(r["excluded_teachers_count"]),
            "sample_fps": float(r["sample_fps"]),
            "duration_sec": float(r["duration_sec"]),
            "frames_analyzed": int(r["frames_analyzed"]),
            "avg_headcount": float(r["avg_headcount"]),
            "peak_headcount": int(r["peak_headcount"]),
            "avg_engagement_score": float(r["avg_engagement_score"]),
            "avg_attention_score": float(r["avg_attention_score"]),
            "class_score": float(r["class_score"]),
            "has_video": bool(r["has_video"]),
            "is_featured": bool(r["is_featured"]) if "is_featured" in r.keys() else False,
            "thumbnail_url": f"/api/v1/clips/{clip_id}/thumbnail.jpg",
            "video_url": f"/api/v1/clips/{clip_id}/video.mp4" if r["has_video"] else None,
            "created_at": r["created_at"],
        }

    def list_clips(
        self,
        tag: str | None = None,
        q: str | None = None,
        classroom_id: int | None = None,
        featured_only: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM clips ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        items = [self._row_to_clip(r) for r in rows]
        if classroom_id is not None:
            items = [c for c in items if c["classroom_id"] == classroom_id]
        if featured_only:
            items = [c for c in items if c.get("is_featured")]
        if tag:
            tl = tag.strip().lower()
            items = [c for c in items if any(tl == str(t).lower() for t in c["tags"])]
        if q:
            ql = q.strip().lower()
            items = [
                c for c in items
                if ql in c["title"].lower()
                or ql in c["filename"].lower()
                or ql in c["subject"].lower()
                or ql in c["instructor_name"].lower()
                or any(ql in str(t).lower() for t in c["tags"])
            ]
        return items

    def get_clip(self, clip_id: int) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        return self._row_to_clip(r) if r else None

    def update_clip(
        self,
        clip_id: int,
        *,
        title: str | None = None,
        subject: str | None = None,
        instructor_name: str | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_clip(clip_id)
        if not existing:
            return None
        new_title = title.strip() if title is not None else existing["title"]
        new_subject = subject.strip() if subject is not None else existing["subject"]
        new_instr = instructor_name.strip() if instructor_name is not None else existing["instructor_name"]
        new_notes = notes.strip() if notes is not None else existing["notes"]
        new_tags = sorted({t.strip() for t in tags if t.strip()}) if tags is not None else existing["tags"]
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE clips
                SET title = ?, subject = ?, instructor_name = ?, notes = ?, tags_json = ?
                WHERE id = ?
                """,
                (new_title, new_subject, new_instr, new_notes, json.dumps(new_tags), clip_id),
            )
        return self.get_clip(clip_id)


    def set_clip_featured(self, clip_id: int, is_featured: bool) -> dict[str, Any] | None:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE clips SET is_featured = ? WHERE id = ?",
                (1 if is_featured else 0, clip_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_clip(clip_id)

    def delete_clip(self, clip_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
            return cur.rowcount > 0

    def create_job(self, job_id: str, filename: str, classroom_id: int = 1) -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO analysis_jobs (id, status, filename, classroom_id, progress_pct, current_frame, total_frames, stage, created_at, updated_at)
                VALUES (?, 'queued', ?, ?, 0.0, 0, 0, 'queued', ?, ?)
                """,
                (job_id, filename, classroom_id, now_iso, now_iso),
            )
        return self.get_job(job_id) or {"id": job_id}

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress_pct: float | None = None,
        current_frame: int | None = None,
        total_frames: int | None = None,
        eta_sec: float | None = None,
        stage: str | None = None,
        clip_id: int | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        now_iso = datetime.now(timezone.utc).isoformat()
        fields = ["updated_at = ?"]
        vals: list[Any] = [now_iso]
        for col, val in [
            ("status", status),
            ("progress_pct", progress_pct),
            ("current_frame", current_frame),
            ("total_frames", total_frames),
            ("eta_sec", eta_sec),
            ("stage", stage),
            ("clip_id", clip_id),
            ("error", error),
        ]:
            if val is not None:
                fields.append(f"{col} = ?")
                vals.append(val)
        vals.append(job_id)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE analysis_jobs SET {', '.join(fields)} WHERE id = ?", vals)
        return self.get_job(job_id)

    def fail_interrupted_jobs(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE analysis_jobs SET status='failed', stage='failed', "
                "error='Interrupted by server restart' "
                "WHERE status NOT IN ('completed', 'failed')"
            )
    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(r) if r else None

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM analysis_jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_dashboard_summary(self) -> DashboardSummary:
        with self._lock:
            rooms = self.list_classrooms()
            cameras = {c.classroom_id: c for c in self.list_cameras()}
            active_sessions = int(
                self._conn.execute("SELECT COUNT(*) FROM sessions WHERE status = 'active'").fetchone()[0]
            )
            total_obs = int(self._conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
            open_alerts = int(
                self._conn.execute("SELECT COUNT(*) FROM alerts WHERE acknowledged = 0").fetchone()[0]
            )

            agg = self._conn.execute(
                """
                SELECT AVG(engagement_score), AVG(attention_score), AVG(noise_level_db)
                FROM (SELECT engagement_score, attention_score, noise_level_db FROM observations ORDER BY id DESC LIMIT 40)
                """
            ).fetchone()
            avg_eng = round(float(agg[0] or 0.0), 1)
            avg_att = round(float(agg[1] or 0.0), 1)
            avg_noise = round(float(agg[2] or 0.0), 1)

            room_summaries: list[ClassroomSummary] = []
            total_students = 0
            for room in rooms:
                latest = self._conn.execute(
                    "SELECT * FROM observations WHERE classroom_id = ? ORDER BY observed_at DESC, id DESC LIMIT 1",
                    (room.id,),
                ).fetchone()
                room_agg = self._conn.execute(
                    """
                    SELECT AVG(engagement_score), AVG(attention_score)
                    FROM observations WHERE classroom_id = ?
                    """,
                    (room.id,),
                ).fetchone()
                room_alerts = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM alerts WHERE classroom_id = ? AND acknowledged = 0",
                        (room.id,),
                    ).fetchone()[0]
                )
                headcount = int(latest["headcount"]) if latest else 0
                total_students += headcount
                cam = cameras.get(room.id)
                room_summaries.append(
                    ClassroomSummary(
                        classroom_id=room.id,
                        classroom_code=room.code,
                        classroom_name=room.name,
                        latest_headcount=headcount,
                        capacity=room.capacity,
                        avg_engagement=round(float(room_agg[0] or 0.0), 1),
                        avg_attention=round(float(room_agg[1] or 0.0), 1),
                        active_alerts=room_alerts,
                        dominant_activity=str(latest["dominant_activity"]) if latest else "idle",
                        camera_status=cam.status.value if cam else "offline",
                        is_simulated=room.is_simulated,
                    )
                )

            trend_rows = self._conn.execute(
                """
                SELECT substr(observed_at, 12, 5) AS hhmm, substr(observed_at, 1, 16) AS minute,
                       ROUND(AVG(engagement_score), 1) AS eng,
                       ROUND(AVG(attention_score), 1) AS att,
                       ROUND(AVG(noise_level_db), 1) AS noise
                FROM observations
                GROUP BY minute
                ORDER BY minute DESC
                LIMIT 16
                """
            ).fetchall()
            trend = [
                {
                    "label": str(r["hhmm"]),
                    "engagement": float(r["eng"] or 0.0),
                    "attention": float(r["att"] or 0.0),
                    "noise_db": float(r["noise"] or 0.0),
                }
                for r in reversed(trend_rows)
            ]

            return DashboardSummary(
                generated_at=datetime.now(timezone.utc),
                demo_mode=self.demo_mode,
                active_sessions=active_sessions,
                total_classrooms=len(rooms),
                total_observations=total_obs,
                open_alerts=open_alerts,
                avg_engagement_score=avg_eng,
                avg_attention_score=avg_att,
                total_students_detected=total_students,
                avg_noise_db=avg_noise,
                inference_mode="SYNTHETIC_DEMO" if self.demo_mode else "HARDWARE_RTSP",
                classrooms=room_summaries,
                engagement_trend=trend,
            )

    def _row_to_user(self, r: sqlite3.Row) -> UserPublic:
        return UserPublic(
            id=r["id"],
            email=r["email"],
            full_name=r["full_name"],
            role=UserRole(r["role"]),
            department=r["department"],
            is_demo_account=bool(r["is_demo_account"]),
            must_change_password=bool(r["must_change_password"]),
        )

    def _row_to_camera(self, r: sqlite3.Row) -> CameraDevice:
        return CameraDevice(
            id=r["id"],
            classroom_id=r["classroom_id"],
            name=r["name"],
            source_type=r["source_type"],
            rtsp_endpoint_masked=r["rtsp_endpoint_masked"],
            resolution=r["resolution"],
            fps=float(r["fps"]),
            status=CameraStatus(r["status"]),
            last_heartbeat_at=datetime.fromisoformat(r["last_heartbeat_at"]),
        )

    def _row_to_session(self, r: sqlite3.Row) -> ClassSession:
        return ClassSession(
            id=r["id"],
            classroom_id=r["classroom_id"],
            classroom_name=r["classroom_name"],
            course_code=r["course_code"],
            subject=r["subject"],
            instructor_name=r["instructor_name"],
            started_at=datetime.fromisoformat(r["started_at"]),
            ended_at=datetime.fromisoformat(r["ended_at"]) if r["ended_at"] else None,
            status=SessionStatus(r["status"]),
            enrolled_count=r["enrolled_count"],
            is_simulated=bool(r["is_simulated"]),
        )

    def _row_to_observation(self, r: sqlite3.Row) -> ObservationEvent:
        return ObservationEvent(
            id=r["id"],
            session_id=r["session_id"],
            classroom_id=r["classroom_id"],
            camera_id=r["camera_id"],
            observed_at=datetime.fromisoformat(r["observed_at"]),
            headcount=r["headcount"],
            engagement_score=float(r["engagement_score"]),
            attention_score=float(r["attention_score"]),
            posture_score=float(r["posture_score"]),
            participation_events=r["participation_events"],
            hand_raises=r["hand_raises"],
            noise_level_db=float(r["noise_level_db"]),
            dominant_activity=r["dominant_activity"],
            zone_occupancy=ZoneOccupancy(
                front=float(r["zone_front"]),
                middle=float(r["zone_middle"]),
                back=float(r["zone_back"]),
            ),
            is_simulated=bool(r["is_simulated"]),
            inference_engine=r["inference_engine"],
            privacy_anonymized=bool(r["privacy_anonymized"]),
            metadata=json.loads(r["metadata_json"] or "{}"),
        )

    def _row_to_alert(self, r: sqlite3.Row) -> AlertRecord:
        return AlertRecord(
            id=r["id"],
            classroom_id=r["classroom_id"],
            session_id=r["session_id"],
            severity=AlertSeverity(r["severity"]),
            category=AlertCategory(r["category"]),
            title=r["title"],
            message=r["message"],
            acknowledged=bool(r["acknowledged"]),
            acknowledged_by=r["acknowledged_by"],
            created_at=datetime.fromisoformat(r["created_at"]),
            acknowledged_at=datetime.fromisoformat(r["acknowledged_at"]) if r["acknowledged_at"] else None,
            is_simulated=bool(r["is_simulated"]),
        )
