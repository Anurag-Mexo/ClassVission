import unittest
from datetime import datetime, timezone

from app.core.models import (
    CameraDevice,
    Classroom,
    ClassSession,
    ZoneOccupancy,
)
from app.services.simulator import ClassroomSimulator, render_app_logo, render_synthetic_classroom_frame


class SimulatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.room = Classroom(id=1, code="CS-101", name="Lab A", building="North", floor=1, capacity=40)
        self.cam = CameraDevice(id=1, classroom_id=1, name="SIM-CAM-01")
        self.session = ClassSession(
            id=1,
            classroom_id=1,
            classroom_name="Lab A",
            course_code="CS-101",
            subject="Algorithms",
            instructor_name="Instructor",
            started_at=datetime.now(timezone.utc),
            enrolled_count=38,
        )

    def test_deterministic_seed(self) -> None:
        sim_a = ClassroomSimulator(seed=12345)
        sim_b = ClassroomSimulator(seed=12345)
        ts = datetime(2026, 12, 26, 9, 0, tzinfo=timezone.utc)
        obs_a, _ = sim_a.generate_observation(self.room, self.cam, self.session, observed_at=ts)
        obs_b, _ = sim_b.generate_observation(self.room, self.cam, self.session, observed_at=ts)
        self.assertEqual(obs_a.model_dump(), obs_b.model_dump())
        self.assertTrue(obs_a.is_simulated)
        self.assertTrue(obs_a.privacy_anonymized)

    def test_low_engagement_and_noise_alerts(self) -> None:
        sim = ClassroomSimulator(seed=7)
        _, alert_low = sim.generate_observation(self.room, self.cam, self.session, scenario="low_engagement")
        # Low engagement range is 32..52; verify at least one alert fires across a short batch
        alerts = [alert_low] if alert_low else []
        for _ in range(10):
            _, a = sim.generate_observation(self.room, self.cam, self.session, scenario="noisy")
            if a:
                alerts.append(a)
        self.assertGreaterEqual(len(alerts), 1)

    def test_render_frame_and_logo_png(self) -> None:
        frame = render_synthetic_classroom_frame(
            classroom_code="CS-101",
            subject="Algorithms",
            headcount=32,
            capacity=40,
            engagement_score=81.5,
            attention_score=84.2,
            noise_db=47.3,
            dominant_activity="interactive_lecture",
            zone_occupancy=ZoneOccupancy(front=0.9, middle=0.75, back=0.5),
        )
        self.assertTrue(frame.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(frame), 5_000)

        logo = render_app_logo(size=128)
        self.assertTrue(logo.startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
