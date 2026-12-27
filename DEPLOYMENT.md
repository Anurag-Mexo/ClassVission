# Edge Service Production Deployment

This FastAPI service handles computer-vision tracking, expression estimation, audio loudness metering (dB), and persistent clip analysis storage.

## Local Run
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## Container Deployment
```bash
docker build -t classvision-edge .
docker run -p 8001:8001 \
  -v $(pwd)/data:/app/data \
  -e EDGE_DB_PATH=/app/data/classvision_edge.db \
  classvision-edge
```

## Persistence Notes
* SQLite runs in WAL mode (`PRAGMA journal_mode=WAL;`) anchored to `edge_service/data/classvision_edge.db`.
* On startup, `reconcile_clips_from_disk()` restores any clip present in `data/clips/<id>/analysis.json` whose DB row is missing.
* `collapse_duplicate_slashes` middleware automatically normalizes `//api/...` paths.
* `GET /api/v1/clips/preloaded-manifest` exposes featured/preloaded clips for Serverpod seeding.
