"""Deterministic synthetic classroom observation & annotated frame generator.

All outputs generated here are explicitly flagged `is_simulated=True` and contain
no real personally identifiable data or camera imagery.
"""

from __future__ import annotations

import io
import math
import random
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.core.models import (
    AlertCategory,
    AlertRecord,
    AlertSeverity,
    CameraDevice,
    Classroom,
    ClassSession,
    ObservationEvent,
    ZoneOccupancy,
)

SCENARIO_PROFILES: dict[str, dict[str, Any]] = {
    "balanced": {
        "engagement": (68.0, 88.0),
        "attention": (70.0, 90.0),
        "posture": (65.0, 86.0),
        "noise": (42.0, 56.0),
        "activities": ["interactive_lecture", "note_taking", "guided_practice", "qa_session"],
        "hand_raise_range": (1, 6),
    },
    "lecture": {
        "engagement": (62.0, 82.0),
        "attention": (66.0, 88.0),
        "posture": (70.0, 89.0),
        "noise": (36.0, 48.0),
        "activities": ["lecture_listening", "note_taking", "slide_review"],
        "hand_raise_range": (0, 4),
    },
    "discussion": {
        "engagement": (78.0, 95.0),
        "attention": (74.0, 92.0),
        "posture": (68.0, 85.0),
        "noise": (54.0, 68.0),
        "activities": ["group_discussion", "peer_collaboration", "qa_session"],
        "hand_raise_range": (3, 10),
    },
    "low_engagement": {
        "engagement": (32.0, 52.0),
        "attention": (30.0, 50.0),
        "posture": (40.0, 60.0),
        "noise": (44.0, 60.0),
        "activities": ["passive_listening", "distraction_spike", "idle_transition"],
        "hand_raise_range": (0, 1),
    },
    "noisy": {
        "engagement": (48.0, 67.0),
        "attention": (42.0, 62.0),
        "posture": (52.0, 70.0),
        "noise": (70.0, 84.0),
        "activities": ["unstructured_chatter", "group_transition", "room_rearrangement"],
        "hand_raise_range": (0, 3),
    },
}


class ClassroomSimulator:
    def __init__(self, seed: int = 20261226) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self._tick = 0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)
        self._tick = 0

    def generate_observation(
        self,
        classroom: Classroom,
        camera: CameraDevice,
        session: ClassSession,
        scenario: str = "balanced",
        observed_at: datetime | None = None,
    ) -> tuple[ObservationEvent, AlertRecord | None]:
        self._tick += 1
        profile = SCENARIO_PROFILES.get(scenario, SCENARIO_PROFILES["balanced"])
        ts = observed_at or datetime.now(timezone.utc)

        # Gentle sinusoidal drift so time-series charts look organic.
        wave = math.sin(self._tick / 3.0) * 4.5
        eng_lo, eng_hi = profile["engagement"]
        att_lo, att_hi = profile["attention"]
        pos_lo, pos_hi = profile["posture"]
        noise_lo, noise_hi = profile["noise"]

        engagement = round(max(5.0, min(99.0, self._rng.uniform(eng_lo, eng_hi) + wave)), 1)
        attention = round(max(5.0, min(99.0, self._rng.uniform(att_lo, att_hi) + wave * 0.8)), 1)
        posture = round(max(10.0, min(99.0, self._rng.uniform(pos_lo, pos_hi) + wave * 0.4)), 1)
        noise_db = round(max(28.0, min(95.0, self._rng.uniform(noise_lo, noise_hi))), 1)

        base_count = max(1, min(classroom.capacity, session.enrolled_count))
        headcount = max(0, min(classroom.capacity, base_count - self._rng.randint(0, max(1, base_count // 12))))

        hr_lo, hr_hi = profile["hand_raise_range"]
        hand_raises = self._rng.randint(hr_lo, hr_hi)
        participation_events = hand_raises + self._rng.randint(0, 6)
        activity = self._rng.choice(profile["activities"])

        zones = ZoneOccupancy(
            front=round(self._rng.uniform(0.68, 0.98), 2),
            middle=round(self._rng.uniform(0.55, 0.92), 2),
            back=round(self._rng.uniform(0.32, 0.85), 2),
        )

        event = ObservationEvent(
            session_id=session.id,
            classroom_id=classroom.id,
            camera_id=camera.id,
            observed_at=ts,
            headcount=headcount,
            engagement_score=engagement,
            attention_score=attention,
            posture_score=posture,
            participation_events=participation_events,
            hand_raises=hand_raises,
            noise_level_db=noise_db,
            dominant_activity=activity,
            zone_occupancy=zones,
            is_simulated=True,
            inference_engine="synthetic-simulator-v1",
            privacy_anonymized=True,
            metadata={
                "scenario": scenario if scenario in SCENARIO_PROFILES else "balanced",
                "seed": self.seed,
                "tick": self._tick,
                "face_recognition_enabled": False,
            },
        )

        alert = self._evaluate_alert_rules(classroom, session, event)
        return event, alert

    def _evaluate_alert_rules(
        self,
        classroom: Classroom,
        session: ClassSession,
        obs: ObservationEvent,
    ) -> AlertRecord | None:
        if obs.engagement_score < 48.0:
            severity = AlertSeverity.CRITICAL if obs.engagement_score < 38.0 else AlertSeverity.WARNING
            return AlertRecord(
                classroom_id=classroom.id,
                session_id=session.id,
                severity=severity,
                category=AlertCategory.LOW_ENGAGEMENT,
                title=f"Low Engagement in {classroom.code}",
                message=(
                    f"[SIMULATED] Engagement dropped to {obs.engagement_score:.1f}% "
                    f"(attention {obs.attention_score:.1f}%) during {obs.dominant_activity}."
                ),
                created_at=obs.observed_at,
                is_simulated=True,
            )

        if obs.noise_level_db >= 70.0:
            return AlertRecord(
                classroom_id=classroom.id,
                session_id=session.id,
                severity=AlertSeverity.WARNING,
                category=AlertCategory.NOISE_SPIKE,
                title=f"Ambient Noise Spike in {classroom.code}",
                message=(
                    f"[SIMULATED] Acoustic level reached {obs.noise_level_db:.1f} dB "
                    f"with {obs.headcount} occupants detected."
                ),
                created_at=obs.observed_at,
                is_simulated=True,
            )

        if classroom.capacity > 0 and (obs.headcount / classroom.capacity) >= 0.96:
            return AlertRecord(
                classroom_id=classroom.id,
                session_id=session.id,
                severity=AlertSeverity.INFO,
                category=AlertCategory.CROWDING,
                title=f"Near Capacity in {classroom.code}",
                message=(
                    f"[SIMULATED] Occupancy reached {obs.headcount}/{classroom.capacity} seats."
                ),
                created_at=obs.observed_at,
                is_simulated=True,
            )
        return None

    def generate_historical_series(
        self,
        classroom: Classroom,
        camera: CameraDevice,
        session: ClassSession,
        points: int = 12,
        interval_minutes: int = 5,
        scenario: str = "balanced",
        end_time: datetime | None = None,
    ) -> tuple[list[ObservationEvent], list[AlertRecord]]:
        now = end_time or datetime.now(timezone.utc)
        events: list[ObservationEvent] = []
        alerts: list[AlertRecord] = []
        for idx in range(points):
            ts = now - timedelta(minutes=(points - 1 - idx) * interval_minutes)
            obs, alert = self.generate_observation(
                classroom=classroom,
                camera=camera,
                session=session,
                scenario=scenario,
                observed_at=ts,
            )
            events.append(obs)
            if alert is not None:
                alerts.append(alert)
        return events, alerts


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_synthetic_classroom_frame(
    classroom_code: str,
    subject: str,
    headcount: int,
    capacity: int,
    engagement_score: float,
    attention_score: float,
    noise_db: float,
    dominant_activity: str,
    zone_occupancy: ZoneOccupancy,
    width: int = 960,
    height: int = 540,
    seed: int = 42,
) -> bytes:
    """Render a privacy-safe synthetic top-down classroom occupancy & heatmap PNG."""
    rng = random.Random(seed + headcount * 17)
    img = Image.new("RGB", (width, height), (14, 23, 38))
    draw = ImageDraw.Draw(img, "RGBA")

    # Background subtle grid
    for gx in range(0, width, 40):
        draw.line([(gx, 0), (gx, height)], fill=(30, 46, 70, 90), width=1)
    for gy in range(0, height, 40):
        draw.line([(0, gy), (width, gy)], fill=(30, 46, 70, 90), width=1)

    # Top bar
    draw.rectangle([0, 0, width, 54], fill=(10, 18, 30, 235))
    title_font = _load_font(18)
    label_font = _load_font(13)
    small_font = _load_font(11)

    draw.text((20, 16), f"CLASSVISION AI  |  {classroom_code} — {subject}", fill=(232, 241, 255), font=title_font)

    # Simulated badge
    draw.rounded_rectangle([width - 235, 13, width - 20, 41], radius=8, fill=(245, 158, 11, 45), outline=(245, 158, 11, 220), width=2)
    draw.text((width - 220, 20), "SIMULATED / ANONYMIZED", fill=(253, 224, 71), font=small_font)

    # Whiteboard / Instructor stage
    draw.rounded_rectangle([140, 74, width - 140, 104], radius=6, fill=(56, 189, 248, 35), outline=(56, 189, 248, 180), width=2)
    draw.text((width // 2 - 115, 82), "INSTRUCTOR ZONE / BOARD", fill=(186, 230, 253), font=small_font)

    # Seating zones with occupancy tint
    zones = [
        ("FRONT ZONE", 120, 1.0 - zone_occupancy.front, zone_occupancy.front),
        ("MIDDLE ZONE", 240, 1.0 - zone_occupancy.middle, zone_occupancy.middle),
        ("BACK ZONE", 360, 1.0 - zone_occupancy.back, zone_occupancy.back),
    ]
    desk_cols = 8
    desk_rows_per_zone = 2
    total_desks = desk_cols * desk_rows_per_zone * len(zones)
    occupied_indices = set(rng.sample(range(total_desks), k=min(headcount, total_desks)))

    heatmap = np.zeros((height, width), dtype=np.float32)
    desk_idx = 0
    for zone_name, y0, _, z_occ in zones:
        fill_alpha = int(18 + 38 * z_occ)
        draw.rounded_rectangle(
            [70, y0 - 8, width - 70, y0 + 96],
            radius=10,
            fill=(16, 185, 129, fill_alpha),
            outline=(52, 211, 153, 95),
            width=1,
        )
        draw.text((82, y0 - 2), f"{zone_name} ({int(z_occ * 100)}%)", fill=(167, 243, 208), font=small_font)

        for r in range(desk_rows_per_zone):
            for c in range(desk_cols):
                dx = 115 + c * 95
                dy = y0 + 18 + r * 40
                draw.rounded_rectangle(
                    [dx, dy, dx + 68, dy + 24],
                    radius=5,
                    fill=(30, 41, 59, 220),
                    outline=(71, 85, 105, 220),
                    width=1,
                )
                if desk_idx in occupied_indices:
                    cx, cy = dx + 34, dy + 12
                    is_engaged = rng.random() < (engagement_score / 100.0)
                    dot_color = (52, 211, 153, 240) if is_engaged else (251, 191, 36, 240)
                    ring_color = (16, 185, 129, 130) if is_engaged else (245, 158, 11, 130)
                    # Anonymized bounding circle (no faces/identities)
                    draw.ellipse([cx - 16, cy - 11, cx + 16, cy + 11], outline=ring_color, width=2)
                    draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=dot_color)
                    y_lo, y_hi = max(0, cy - 28), min(height, cy + 28)
                    x_lo, x_hi = max(0, cx - 28), min(width, cx + 28)
                    yy, xx = np.ogrid[y_lo:y_hi, x_lo:x_hi]
                    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
                    heatmap[y_lo:y_hi, x_lo:x_hi] += np.exp(-dist_sq / (2.0 * 16.0 ** 2))
                desk_idx += 1

    # Composite gentle Gaussian attention heatmap
    max_val = float(heatmap.max())
    if max_val > 0:
        norm = heatmap / max_val
        overlay = np.zeros((height, width, 4), dtype=np.uint8)
        overlay[..., 0] = np.clip(norm * 255 * 0.15, 0, 255).astype(np.uint8)
        overlay[..., 1] = np.clip(norm * 230, 0, 255).astype(np.uint8)
        overlay[..., 2] = np.clip(norm * 190, 0, 255).astype(np.uint8)
        overlay[..., 3] = np.clip(norm * 75, 0, 75).astype(np.uint8)
        heat_img = Image.fromarray(overlay, mode="RGBA")
        img = Image.alpha_composite(img.convert("RGBA"), heat_img).convert("RGB")
        draw = ImageDraw.Draw(img, "RGBA")

    # Bottom HUD telemetry strip
    draw.rectangle([0, height - 62, width, height], fill=(10, 18, 30, 238))
    metrics = [
        ("OCCUPANCY", f"{headcount} / {capacity}"),
        ("ENGAGEMENT", f"{engagement_score:.1f}%"),
        ("ATTENTION", f"{attention_score:.1f}%"),
        ("ACOUSTIC", f"{noise_db:.1f} dB"),
        ("ACTIVITY", dominant_activity.replace("_", " ").upper()),
    ]
    for idx, (label, value) in enumerate(metrics):
        mx = 24 + idx * 188
        draw.text((mx, height - 50), label, fill=(148, 163, 184), font=small_font)
        draw.text((mx, height - 32), value, fill=(241, 245, 249), font=label_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_app_logo(size: int = 256) -> bytes:
    """Render a crisp geometric ClassVision AI emblem PNG."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    pad = int(size * 0.06)
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=int(size * 0.22),
        fill=(15, 23, 42, 255),
        outline=(56, 189, 248, 255),
        width=max(4, size // 32),
    )

    # Stylized vision eye + lens rings
    cx, cy = size // 2, size // 2
    draw.arc([int(size * 0.18), int(size * 0.25), int(size * 0.82), int(size * 0.75)], 200, 340, fill=(56, 189, 248, 255), width=max(5, size // 24))
    draw.arc([int(size * 0.18), int(size * 0.25), int(size * 0.82), int(size * 0.75)], 20, 160, fill=(52, 211, 153, 255), width=max(5, size // 24))
    r_outer = int(size * 0.14)
    r_inner = int(size * 0.065)
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=(30, 41, 59, 255), outline=(56, 189, 248, 255), width=max(4, size // 36))
    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=(52, 211, 153, 255))

    # Corner analytics nodes
    for nx, ny, col in [
        (int(size * 0.24), int(size * 0.26), (52, 211, 153, 255)),
        (int(size * 0.76), int(size * 0.26), (56, 189, 248, 255)),
        (int(size * 0.24), int(size * 0.74), (251, 191, 36, 255)),
        (int(size * 0.76), int(size * 0.74), (56, 189, 248, 255)),
    ]:
        nr = max(5, size // 28)
        draw.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=col)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
