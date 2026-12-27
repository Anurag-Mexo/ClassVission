"""Zero-extra-dependency HTTP server mirroring the FastAPI Edge Service contract.

Used automatically when FastAPI/Uvicorn are not installed, and in sandbox smoke tests.
"""

from __future__ import annotations

import json
import signal
import sys
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from app import __version__
from app.core.config import EdgeSettings, load_settings
from app.core.models import (
    LoginRequest,
    PasswordChangeRequest,
    SimulateBatchRequest,
)
from app.core.security import issue_token, verify_token
from app.services.detector import HardwareRTSPAdapter
from app.services.simulator import render_synthetic_classroom_frame
from app.services.store import EdgeStore


class EdgeRuntime:
    def __init__(self, settings: EdgeSettings | None = None) -> None:
        self.settings = settings or load_settings()
        self.store = EdgeStore(
            db_path=self.settings.db_path,
            demo_mode=self.settings.demo_mode,
            seed=self.settings.simulation_seed,
        )
        self.hardware_adapter = HardwareRTSPAdapter(stream_urls=self.settings.rtsp_stream_urls)

    def authenticate_header(self, auth_header: str | None) -> dict[str, Any] | None:
        if not auth_header or not auth_header.lower().startswith("bearer "):
            return None
        token = auth_header.split(" ", 1)[1].strip()
        return verify_token(token, self.settings.token_secret)

    def close(self) -> None:
        self.store.close()


def create_http_server(runtime: EdgeRuntime, host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    bind_host = host or runtime.settings.host
    bind_port = runtime.settings.port if port is None else port

    class Handler(BaseHTTPRequestHandler):
        server_version = f"ClassVisionEdge/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if runtime.settings.log_level.upper() == "DEBUG":
                super().log_message(format, *args)

        def _cors_headers(self) -> None:
            origin = self.headers.get("Origin")
            if origin and (origin in runtime.settings.allowed_origins or runtime.settings.demo_mode):
                self.send_header("Access-Control-Allow-Origin", origin)
            else:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self._cors_headers()
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            if length > 1_048_576:
                raise ValueError("Payload too large")
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON object required")
            return parsed

        def _require_auth(self) -> dict[str, Any] | None:
            claims = runtime.authenticate_header(self.headers.get("Authorization"))
            if claims is None:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"detail": "Valid bearer token required."})
                return None
            return claims

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors_headers()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "classvision-edge",
                        "version": __version__,
                        "demo_mode": runtime.settings.demo_mode,
                        "server_flavor": "stdlib-http",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                return

            if path == "/status":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "demo_mode": runtime.settings.demo_mode,
                        "app_env": runtime.settings.app_env,
                        "counts": runtime.store.table_counts(),
                        "hardware": runtime.hardware_adapter.capabilities(),
                        "privacy": {
                            "blur_faces": runtime.settings.privacy_blur_faces,
                            "store_raw_video": runtime.settings.privacy_store_raw_video,
                        },
                    },
                )
                return

            if path == "/api/v1/demo/accounts":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "demo_mode": runtime.settings.demo_mode,
                        "accounts": runtime.store.list_demo_credentials_info(),
                    },
                )
                return

            if path == "/api/v1/classrooms":
                self._send_json(
                    HTTPStatus.OK,
                    [c.model_dump(mode="json") for c in runtime.store.list_classrooms()],
                )
                return

            if path == "/api/v1/cameras":
                self._send_json(
                    HTTPStatus.OK,
                    [c.model_dump(mode="json") for c in runtime.store.list_cameras()],
                )
                return

            if path == "/api/v1/sessions":
                self._send_json(
                    HTTPStatus.OK,
                    [s.model_dump(mode="json") for s in runtime.store.list_sessions()],
                )
                return

            if path == "/api/v1/observations":
                cid = int(qs["classroom_id"][0]) if "classroom_id" in qs else None
                limit = int(qs["limit"][0]) if "limit" in qs else 40
                obs = runtime.store.list_observations(classroom_id=cid, limit=limit)
                self._send_json(HTTPStatus.OK, [o.model_dump(mode="json") for o in obs])
                return

            if path == "/api/v1/alerts":
                only_open = qs.get("only_open", ["false"])[0].lower() in {"1", "true", "yes"}
                limit = int(qs["limit"][0]) if "limit" in qs else 50
                alerts = runtime.store.list_alerts(only_open=only_open, limit=limit)
                self._send_json(HTTPStatus.OK, [a.model_dump(mode="json") for a in alerts])
                return

            if path == "/api/v1/analytics/summary":
                summary = runtime.store.get_dashboard_summary()
                self._send_json(HTTPStatus.OK, summary.model_dump(mode="json"))
                return

            if path == "/api/v1/stream/frame.png":
                cid = int(qs.get("classroom_id", ["1"])[0])
                room = runtime.store.get_classroom(cid) or runtime.store.list_classrooms()[0]
                obs_list = runtime.store.list_observations(classroom_id=room.id, limit=1)
                sess = runtime.store.get_active_session_for_classroom(room.id)
                if not obs_list:
                    runtime.store.simulate_observations(classroom_id=room.id, count=1)
                    obs_list = runtime.store.list_observations(classroom_id=room.id, limit=1)
                obs = obs_list[0]
                png = render_synthetic_classroom_frame(
                    classroom_code=room.code,
                    subject=sess.subject if sess else room.name,
                    headcount=obs.headcount,
                    capacity=room.capacity,
                    engagement_score=obs.engagement_score,
                    attention_score=obs.attention_score,
                    noise_db=obs.noise_level_db,
                    dominant_activity=obs.dominant_activity,
                    zone_occupancy=obs.zone_occupancy,
                    seed=room.id * 101 + (obs.id or 0),
                )
                self._send_bytes(HTTPStatus.OK, png, "image/png")
                return

            if path == "/api/v1/auth/me":
                claims = self._require_auth()
                if claims is None:
                    return
                user = runtime.store.get_user_by_id(int(claims["sub"]))
                if not user:
                    self._send_json(HTTPStatus.NOT_FOUND, {"detail": "User not found."})
                    return
                self._send_json(HTTPStatus.OK, user.model_dump(mode="json"))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"detail": f"Route not found: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"

            try:
                body = self._read_json()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(exc)})
                return

            if path == "/api/v1/auth/login":
                try:
                    req = LoginRequest.model_validate(body)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"detail": exc.errors()})
                    return
                user = runtime.store.authenticate_user(req.email, req.password)
                if user is None:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"detail": "Invalid email or password."})
                    return
                token, exp = issue_token(
                    {"sub": str(user.id), "email": user.email, "role": user.role.value},
                    secret=runtime.settings.token_secret,
                    ttl_seconds=runtime.settings.token_ttl_seconds,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "access_token": token,
                        "token_type": "bearer",
                        "expires_at": datetime.fromtimestamp(exp, tz=timezone.utc).isoformat(),
                        "user": user.model_dump(mode="json"),
                        "demo_mode": runtime.settings.demo_mode,
                    },
                )
                return

            if path == "/api/v1/auth/change-password":
                claims = self._require_auth()
                if claims is None:
                    return
                try:
                    req = PasswordChangeRequest.model_validate(body)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"detail": exc.errors()})
                    return
                ok = runtime.store.change_password(int(claims["sub"]), req.current_password, req.new_password)
                if not ok:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"detail": "Current password is incorrect."})
                    return
                self._send_json(HTTPStatus.OK, {"status": "password_updated"})
                return

            if path == "/api/v1/observations/simulate":
                if not runtime.settings.demo_mode:
                    self._send_json(HTTPStatus.FORBIDDEN, {"detail": "Simulation is disabled when DEMO_MODE=false."})
                    return
                try:
                    req = SimulateBatchRequest.model_validate(body)
                except ValidationError as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"detail": exc.errors()})
                    return
                obs_list, alert_list = runtime.store.simulate_observations(
                    classroom_id=req.classroom_id,
                    count=req.count,
                    scenario=req.scenario,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "created_observations": len(obs_list),
                        "created_alerts": len(alert_list),
                        "observations": [o.model_dump(mode="json") for o in obs_list],
                        "alerts": [a.model_dump(mode="json") for a in alert_list],
                    },
                )
                return

            if path == "/api/v1/demo/reset":
                if not runtime.settings.demo_mode:
                    self._send_json(HTTPStatus.FORBIDDEN, {"detail": "Demo reset disabled in production."})
                    return
                counts = runtime.store.seed_demo_data(force_reset=True)
                self._send_json(HTTPStatus.OK, {"status": "reset_complete", "counts": counts})
                return

            if path.startswith("/api/v1/alerts/") and path.endswith("/acknowledge"):
                parts = path.split("/")
                if len(parts) == 6 and parts[4].isdigit():
                    claims = runtime.authenticate_header(self.headers.get("Authorization"))
                    actor = str(claims["email"]) if claims else ("demo-operator@classvision.local" if runtime.settings.demo_mode else "")
                    if not actor:
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"detail": "Authentication required."})
                        return
                    updated = runtime.store.acknowledge_alert(int(parts[4]), actor)
                    if updated is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Alert not found."})
                        return
                    self._send_json(HTTPStatus.OK, updated.model_dump(mode="json"))
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"detail": f"Route not found: {path}"})

    return ThreadingHTTPServer((bind_host, bind_port), Handler)


def main() -> None:
    runtime = EdgeRuntime()
    server = create_http_server(runtime)

    def _shutdown(signum: int, frame: Any) -> None:  # noqa: ARG001
        server.shutdown()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    print(f"ClassVision AI Edge Demo Server (stdlib HTTP) listening on http://{runtime.settings.host}:{runtime.settings.port}")
    print(f"DEMO_MODE={runtime.settings.demo_mode} | DB={runtime.settings.db_path}")
    try:
        server.serve_forever()
    finally:
        runtime.close()
        server.server_close()


if __name__ == "__main__":
    main()
