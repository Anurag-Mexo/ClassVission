import threading
import unittest

import requests

from app.core.config import EdgeSettings
from app.demo_server import EdgeRuntime, create_http_server


class DemoServerApiTests(unittest.TestCase):
    def setUp(self) -> None:
        settings = EdgeSettings(
            app_env="test",
            demo_mode=True,
            host="127.0.0.1",
            port=0,
            db_path=":memory:",
            simulation_seed=20261226,
            camera_fps=1.0,
            token_ttl_seconds=3600,
            token_secret="api-test-secret",
            backend_ingest_url="http://127.0.0.1:8080/api/edge/observations",
            backend_sync_enabled=False,
            edge_shared_secret="api-test-edge",
            privacy_blur_faces=True,
            privacy_store_raw_video=False,
            rtsp_stream_urls=(),
            allowed_origins=("*",),
            log_level="ERROR",
        )
        self.runtime = EdgeRuntime(settings=settings)
        self.server = create_http_server(self.runtime, host="127.0.0.1", port=0)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.runtime.close()

    def test_end_to_end_demo_workflow(self) -> None:
        # 1. Health & status
        r_health = requests.get(f"{self.base}/health", timeout=5)
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["demo_mode"])

        r_status = requests.get(f"{self.base}/status", timeout=5)
        self.assertEqual(r_status.status_code, 200)
        self.assertEqual(r_status.json()["counts"]["classrooms"], 4)

        # 2. Protected route without token -> 401
        self.assertEqual(requests.get(f"{self.base}/api/v1/auth/me", timeout=5).status_code, 401)

        # 3. Login with demo admin account
        r_login = requests.post(
            f"{self.base}/api/v1/auth/login",
            json={"email": "admin@classvision.local", "password": "AdminDemo!2026"},
            timeout=5,
        )
        self.assertEqual(r_login.status_code, 200)
        token = r_login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        r_me = requests.get(f"{self.base}/api/v1/auth/me", headers=headers, timeout=5)
        self.assertEqual(r_me.status_code, 200)
        self.assertEqual(r_me.json()["role"], "admin")

        # 4. Simulate new noisy observations and inspect dashboard
        r_sim = requests.post(
            f"{self.base}/api/v1/observations/simulate",
            json={"classroom_id": 1, "count": 2, "scenario": "noisy"},
            timeout=5,
        )
        self.assertEqual(r_sim.status_code, 200)
        self.assertEqual(r_sim.json()["created_observations"], 2)

        r_sum = requests.get(f"{self.base}/api/v1/analytics/summary", timeout=5)
        self.assertEqual(r_sum.status_code, 200)
        self.assertEqual(r_sum.json()["total_observations"], 34)

        # 5. Fetch synthetic rendered PNG frame
        r_frame = requests.get(f"{self.base}/api/v1/stream/frame.png?classroom_id=1", timeout=5)
        self.assertEqual(r_frame.status_code, 200)
        self.assertEqual(r_frame.headers["Content-Type"], "image/png")
        self.assertTrue(r_frame.content.startswith(b"\x89PNG\r\n\x1a\n"))

        # 6. Acknowledge an alert with auth token
        alerts = requests.get(f"{self.base}/api/v1/alerts?only_open=true", timeout=5).json()
        self.assertGreaterEqual(len(alerts), 1)
        aid = alerts[0]["id"]
        r_ack = requests.post(f"{self.base}/api/v1/alerts/{aid}/acknowledge", headers=headers, timeout=5)
        self.assertEqual(r_ack.status_code, 200)
        self.assertTrue(r_ack.json()["acknowledged"])

        # 7. Demo reset restores baseline counts
        r_reset = requests.post(f"{self.base}/api/v1/demo/reset", timeout=5)
        self.assertEqual(r_reset.status_code, 200)
        self.assertEqual(r_reset.json()["counts"]["observations"], 32)


if __name__ == "__main__":
    unittest.main()
