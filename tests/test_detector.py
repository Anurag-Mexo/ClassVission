import unittest

import numpy as np

from app.services.detector import FrameAnalyzer, HardwareRTSPAdapter


class DetectorTests(unittest.TestCase):
    def test_frame_analyzer_motion_detection(self) -> None:
        analyzer = FrameAnalyzer(blur_faces=True)
        frame1 = np.full((120, 160, 3), 50, dtype=np.uint8)
        res1 = analyzer.analyze_frame(frame1)
        self.assertEqual(res1.width, 160)
        self.assertEqual(res1.height, 120)
        self.assertEqual(res1.motion_score, 0.0)
        self.assertTrue(res1.privacy_anonymized)

        frame2 = frame1.copy()
        frame2[20:80, 40:100, :] = 220
        res2 = analyzer.analyze_frame(frame2)
        self.assertGreater(res2.motion_score, 10.0)
        self.assertGreaterEqual(res2.estimated_occupancy_regions, 1)

    def test_hardware_adapter_stub_reports_status(self) -> None:
        adapter = HardwareRTSPAdapter()
        caps = adapter.capabilities()
        self.assertFalse(caps["rtsp_configured"])
        self.assertEqual(caps["status"], "requires_configuration")
        with self.assertRaises(NotImplementedError):
            adapter.open_stream(0)


if __name__ == "__main__":
    unittest.main()
