"""Pydantic v2 domain models shared across API, simulator, and storage."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UserRole(str, Enum):
    ADMIN = "admin"
    PRINCIPAL = "principal"
    TEACHER = "teacher"
    OPERATOR = "operator"


class CameraStatus(str, Enum):
    SIMULATED = "simulated"
    ONLINE = "online"
    OFFLINE = "offline"
    MAINTENANCE = "maintenance"


class SessionStatus(str, Enum):
    SCHEDULED = "scheduled"
    ACTIVE = "active"
    COMPLETED = "completed"


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertCategory(str, Enum):
    LOW_ENGAGEMENT = "low_engagement"
    CROWDING = "crowding"
    CAMERA_HEALTH = "camera_health"
    NOISE_SPIKE = "noise_spike"
    DISTRACTION_CLUSTER = "distraction_cluster"


class UserPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    role: UserRole
    department: str
    is_demo_account: bool = False
    must_change_password: bool = False


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=160)
    password: str = Field(min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserPublic
    demo_mode: bool


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=10, max_length=256)


class Classroom(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    code: str
    name: str
    building: str
    floor: int
    capacity: int
    privacy_zone_enabled: bool = True
    is_simulated: bool = True


class CameraDevice(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    classroom_id: int
    name: str
    source_type: str = "synthetic"
    rtsp_endpoint_masked: str | None = None
    resolution: str = "1280x720"
    fps: float = 1.0
    status: CameraStatus = CameraStatus.SIMULATED
    last_heartbeat_at: datetime = Field(default_factory=utc_now)


class ClassSession(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    classroom_id: int
    classroom_name: str
    course_code: str
    subject: str
    instructor_name: str
    started_at: datetime
    ended_at: datetime | None = None
    status: SessionStatus = SessionStatus.ACTIVE
    enrolled_count: int = Field(ge=0)
    is_simulated: bool = True


class ZoneOccupancy(BaseModel):
    front: float = Field(ge=0.0, le=1.0)
    middle: float = Field(ge=0.0, le=1.0)
    back: float = Field(ge=0.0, le=1.0)


class ObservationEvent(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    session_id: int
    classroom_id: int
    camera_id: int
    observed_at: datetime = Field(default_factory=utc_now)
    headcount: int = Field(ge=0, le=500)
    engagement_score: float = Field(ge=0.0, le=100.0)
    attention_score: float = Field(ge=0.0, le=100.0)
    posture_score: float = Field(ge=0.0, le=100.0)
    participation_events: int = Field(ge=0, le=200)
    hand_raises: int = Field(ge=0, le=200)
    noise_level_db: float = Field(ge=20.0, le=120.0)
    dominant_activity: str
    zone_occupancy: ZoneOccupancy
    is_simulated: bool = True
    inference_engine: str = "synthetic-simulator-v1"
    privacy_anonymized: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class AlertRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    classroom_id: int
    session_id: int | None = None
    severity: AlertSeverity
    category: AlertCategory
    title: str
    message: str
    acknowledged: bool = False
    acknowledged_by: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    acknowledged_at: datetime | None = None
    is_simulated: bool = True


class SimulateBatchRequest(BaseModel):
    classroom_id: int | None = None
    count: int = Field(default=1, ge=1, le=25)
    scenario: str = Field(
        default="balanced",
        description="One of: balanced, lecture, discussion, low_engagement, noisy",
    )


class ClassroomSummary(BaseModel):
    classroom_id: int
    classroom_code: str
    classroom_name: str
    latest_headcount: int
    capacity: int
    avg_engagement: float
    avg_attention: float
    active_alerts: int
    dominant_activity: str
    camera_status: str
    is_simulated: bool


class DashboardSummary(BaseModel):
    generated_at: datetime
    demo_mode: bool
    active_sessions: int
    total_classrooms: int
    total_observations: int
    open_alerts: int
    avg_engagement_score: float
    avg_attention_score: float
    total_students_detected: int
    avg_noise_db: float
    inference_mode: str
    classrooms: list[ClassroomSummary]
    engagement_trend: list[dict[str, Any]]
