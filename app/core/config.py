"""Environment-driven runtime configuration with safe development defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env parser so zero extra dependencies are required."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass(frozen=True)
class EdgeSettings:
    app_env: str
    demo_mode: bool
    host: str
    port: int
    db_path: str
    simulation_seed: int
    camera_fps: float
    token_ttl_seconds: int
    token_secret: str
    backend_ingest_url: str
    backend_sync_enabled: bool
    edge_shared_secret: str
    privacy_blur_faces: bool
    privacy_store_raw_video: bool
    rtsp_stream_urls: tuple[str, ...]
    allowed_origins: tuple[str, ...]
    log_level: str

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


def load_settings(env_file: Path | None = None) -> EdgeSettings:
    if env_file is not None:
        _load_dotenv(env_file)
    else:
        _load_dotenv(Path.cwd() / ".env")

    app_env = os.getenv("APP_ENV", "development").strip()
    is_prod = app_env.lower() == "production"
    demo_mode = _as_bool(os.getenv("DEMO_MODE"), default=not is_prod)

    rtsp_raw = os.getenv("RTSP_STREAM_URLS", "")
    rtsp_urls = tuple(u.strip() for u in rtsp_raw.split(",") if u.strip())

    origins_raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8082,http://127.0.0.1:8082",
    )
    allowed_origins = tuple(o.strip() for o in origins_raw.split(",") if o.strip())

    # Production MUST supply explicit signing secrets via environment variables.
    default_secret = "" if is_prod else "classvision-dev-ephemeral-signing-key-change-me"
    token_secret = os.getenv("EDGE_TOKEN_SECRET", default_secret)
    if is_prod and not token_secret:
        raise ValueError("EDGE_TOKEN_SECRET must be set when APP_ENV=production")

    edge_shared_secret = os.getenv(
        "EDGE_SHARED_SECRET",
        "" if is_prod else "dev-only-change-before-deploy",
    )

    return EdgeSettings(
        app_env=app_env,
        demo_mode=demo_mode,
        host=os.getenv("EDGE_HOST", "127.0.0.1"),
        port=int(os.getenv("EDGE_PORT", "8001")),
        db_path=(
            os.getenv("EDGE_DB_PATH")
            if os.getenv("EDGE_DB_PATH") and os.path.isabs(os.getenv("EDGE_DB_PATH", ""))
            else str((Path(__file__).resolve().parent.parent.parent / (os.getenv("EDGE_DB_PATH") or "data/classvision_edge.db")).resolve())
        ),
        simulation_seed=int(os.getenv("EDGE_SIMULATION_SEED", "20261226")),
        camera_fps=float(os.getenv("EDGE_CAMERA_FPS", "1.0")),
        token_ttl_seconds=int(os.getenv("EDGE_TOKEN_TTL_SECONDS", "28800")),
        token_secret=token_secret,
        backend_ingest_url=os.getenv(
            "BACKEND_INGEST_URL",
            "http://127.0.0.1:8080/api/edge/observations",
        ),
        backend_sync_enabled=_as_bool(os.getenv("BACKEND_SYNC_ENABLED"), default=False),
        edge_shared_secret=edge_shared_secret,
        privacy_blur_faces=_as_bool(os.getenv("PRIVACY_BLUR_FACES"), default=True),
        privacy_store_raw_video=_as_bool(os.getenv("PRIVACY_STORE_RAW_VIDEO"), default=False),
        rtsp_stream_urls=rtsp_urls,
        allowed_origins=allowed_origins,
        log_level=os.getenv("EDGE_LOG_LEVEL", "INFO"),
    )
