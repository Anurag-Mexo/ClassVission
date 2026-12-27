"""HTTP client that forwards observation batches to the Serverpod backend."""

from __future__ import annotations

from collections import deque
from typing import Sequence

import requests

from app.core.models import ObservationEvent


class BackendSyncClient:
    def __init__(
        self,
        ingest_url: str,
        shared_secret: str,
        timeout_seconds: float = 5.0,
        max_buffer_size: int = 200,
    ) -> None:
        self.ingest_url = ingest_url
        self.shared_secret = shared_secret
        self.timeout_seconds = timeout_seconds
        self._buffer: deque[dict] = deque(maxlen=max_buffer_size)

    @property
    def buffered_count(self) -> int:
        return len(self._buffer)

    def push_observations(self, observations: Sequence[ObservationEvent]) -> dict[str, int | bool]:
        if not observations:
            return {"sent": 0, "buffered": len(self._buffer), "ok": True}

        payloads = [obs.model_dump(mode="json") for obs in observations]
        return self._post_batch(payloads)

    def flush_buffer(self) -> dict[str, int | bool]:
        if not self._buffer:
            return {"sent": 0, "buffered": 0, "ok": True}
        pending = list(self._buffer)
        self._buffer.clear()
        return self._post_batch(pending)

    def _post_batch(self, items: list[dict]) -> dict[str, int | bool]:
        headers = {
            "Content-Type": "application/json",
            "X-ClassVision-Edge-Key": self.shared_secret,
        }
        try:
            response = requests.post(
                self.ingest_url,
                json={"observations": items},
                headers=headers,
                timeout=self.timeout_seconds,
            )
            if 200 <= response.status_code < 300:
                return {"sent": len(items), "buffered": len(self._buffer), "ok": True}
        except requests.RequestException:
            pass

        for item in items:
            self._buffer.append(item)
        return {"sent": 0, "buffered": len(self._buffer), "ok": False}
