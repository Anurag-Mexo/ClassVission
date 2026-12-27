import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from app.core.models import ObservationEvent, ZoneOccupancy
from app.services.backend_client import BackendSyncClient


class BackendClientTests(unittest.TestCase):
    def test_push_and_buffer_on_failure(self) -> None:
        received: list[dict] = []

        class MockBackend(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append({"key": self.headers.get("X-ClassVision-Edge-Key"), "body": body})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"accepted":1}')

        server = HTTPServer(("127.0.0.1", 0), MockBackend)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            obs = ObservationEvent(
                session_id=1,
                classroom_id=1,
                camera_id=1,
                headcount=25,
                engagement_score=80.0,
                attention_score=82.0,
                posture_score=78.0,
                participation_events=4,
                hand_raises=2,
                noise_level_db=46.0,
                dominant_activity="lecture_listening",
                zone_occupancy=ZoneOccupancy(front=0.9, middle=0.7, back=0.5),
            )
            client = BackendSyncClient(
                ingest_url=f"http://127.0.0.1:{port}/api/edge/observations",
                shared_secret="test-edge-key",
            )
            res = client.push_observations([obs])
            self.assertTrue(res["ok"])
            self.assertEqual(res["sent"], 1)
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["key"], "test-edge-key")

            # Verify offline buffering on unreachable endpoint
            bad_client = BackendSyncClient(
                ingest_url="http://127.0.0.1:1/unreachable",
                shared_secret="test-edge-key",
                timeout_seconds=0.5,
            )
            fail_res = bad_client.push_observations([obs])
            self.assertFalse(fail_res["ok"])
            self.assertEqual(fail_res["buffered"], 1)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
