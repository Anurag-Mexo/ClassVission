"""CLI helpers for ClassVision AI Edge Service demo initialization and asset export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import load_settings
from app.services.simulator import render_app_logo, render_synthetic_classroom_frame
from app.services.store import EdgeStore


def main() -> None:
    parser = argparse.ArgumentParser(description="ClassVision AI Edge Service CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-demo", help="Initialize SQLite DB and seed deterministic demo records.")

    export_cmd = sub.add_parser("export-snapshot", help="Export JSON demo snapshot for Flutter offline mode.")
    export_cmd.add_argument("--out", required=True, help="Output JSON path")

    frame_cmd = sub.add_parser("render-frame", help="Render a synthetic classroom heatmap PNG.")
    frame_cmd.add_argument("--classroom-id", type=int, default=1)
    frame_cmd.add_argument("--out", required=True, help="Output PNG path")

    logo_cmd = sub.add_parser("render-logo", help="Render the geometric ClassVision AI logo PNG.")
    logo_cmd.add_argument("--out", required=True, help="Output PNG path")
    logo_cmd.add_argument("--size", type=int, default=256)

    args = parser.parse_args()
    settings = load_settings()

    if args.command == "render-logo":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(render_app_logo(size=args.size))
        print(f"Wrote logo: {out} ({out.stat().st_size} bytes)")
        return

    store = EdgeStore(db_path=settings.db_path, demo_mode=True, seed=settings.simulation_seed)
    try:
        if args.command == "init-demo":
            print(json.dumps({"status": "initialized", "counts": store.table_counts()}, indent=2))
        elif args.command == "export-snapshot":
            payload = {
                "summary": store.get_dashboard_summary().model_dump(mode="json"),
                "classrooms": [c.model_dump(mode="json") for c in store.list_classrooms()],
                "cameras": [c.model_dump(mode="json") for c in store.list_cameras()],
                "sessions": [s.model_dump(mode="json") for s in store.list_sessions()],
                "observations": [o.model_dump(mode="json") for o in store.list_observations(limit=32)],
                "alerts": [a.model_dump(mode="json") for a in store.list_alerts(limit=30)],
                "demo_accounts": store.list_demo_credentials_info(),
            }
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Wrote snapshot: {out} ({out.stat().st_size} bytes)")
        elif args.command == "render-frame":
            room = store.get_classroom(args.classroom_id) or store.list_classrooms()[0]
            sess = store.get_active_session_for_classroom(room.id)
            obs = store.list_observations(classroom_id=room.id, limit=1)[0]
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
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
            out.write_bytes(png)
            print(f"Wrote frame: {out} ({out.stat().st_size} bytes)")
    finally:
        store.close()


if __name__ == "__main__":
    main()
