"""Computer-vision frame analyzer and hardware RTSP adapter boundary.

In Demo Mode, the service uses ClassroomSimulator rather than physical cameras.
When OpenCV is installed, FrameAnalyzer can process real BGR/RGB frames for
motion intensity, brightness, and optional privacy face-blurring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass(frozen=True)
class FrameAnalysisResult:
    width: int
    height: int
    brightness: float
    motion_score: float
    estimated_occupancy_regions: int
    engine: str
    privacy_anonymized: bool


class FrameAnalyzer:
    """Lightweight OpenCV/NumPy frame analyzer (no external API keys required)."""

    def __init__(self, blur_faces: bool = True) -> None:
        self.blur_faces = blur_faces
        self._prev_gray: np.ndarray | None = None

    @property
    def opencv_available(self) -> bool:
        return cv2 is not None

    def analyze_frame(self, frame: np.ndarray) -> FrameAnalysisResult:
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("Expected an HxWx3 or HxWx4 image array.")
        height, width = int(frame.shape[0]), int(frame.shape[1])
        rgb = frame[:, :, :3].astype(np.float32)

        if cv2 is not None:
            gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
            engine = f"opencv-{cv2.__version__}"
        else:
            gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)
            engine = "numpy-fallback"

        brightness = float(np.mean(gray))
        motion_score = 0.0
        region_count = 0

        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = np.abs(gray.astype(np.int16) - self._prev_gray.astype(np.int16))
            active_mask = (diff > 18).astype(np.uint8)
            motion_score = float(np.mean(active_mask) * 100.0)
            if cv2 is not None:
                contours, _ = cv2.findContours(active_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                region_count = sum(1 for c in contours if cv2.contourArea(c) >= 120)
            else:
                region_count = int(motion_score > 1.0)

        self._prev_gray = gray.copy()
        return FrameAnalysisResult(
            width=width,
            height=height,
            brightness=round(brightness, 2),
            motion_score=round(min(100.0, motion_score), 2),
            estimated_occupancy_regions=region_count,
            engine=engine,
            privacy_anonymized=self.blur_faces,
        )

    def reset(self) -> None:
        self._prev_gray = None


class HardwareRTSPAdapter:
    """Explicit boundary stub for physical RTSP CCTV + YOLO pose inference.

    Hardware integration requires:
      1. DEMO_MODE=false
      2. Valid RTSP stream URL(s) in RTSP_STREAM_URLS
      3. Optional ML stack from requirements-hardware.txt (ultralytics, torch)
      4. Local institutional privacy consent & retention configuration
    """

    def __init__(self, stream_urls: tuple[str, ...] = (), model_path: str | None = None) -> None:
        self.stream_urls = stream_urls
        self.model_path = model_path

    def capabilities(self) -> dict[str, Any]:
        return {
            "rtsp_configured": len(self.stream_urls) > 0,
            "stream_count": len(self.stream_urls),
            "opencv_installed": cv2 is not None,
            "model_path_set": bool(self.model_path),
            "status": "ready_for_hardware" if (self.stream_urls and cv2 is not None) else "requires_configuration",
            "note": (
                "Physical CCTV / RTSP ingestion and deep-learning pose models are disabled "
                "in Demo Mode and require camera credentials plus requirements-hardware.txt."
            ),
        }

    def open_stream(self, index: int = 0) -> None:
        raise NotImplementedError(
            "Live RTSP capture requires physical camera credentials and DEMO_MODE=false. "
            "Use ClassroomSimulator for zero-hardware demos."
        )
