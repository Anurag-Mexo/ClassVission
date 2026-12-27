"""CPU-friendly facial expression estimator with optional FER/DeepFace hooks.

Runs on the person ROI *before* privacy face blurring so the saved annotated
frames and video stay anonymized while still reporting aggregate expressions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from fer import FER  # type: ignore
    _HAS_FER = True
except Exception:
    FER = None
    _HAS_FER = False


class ExpressionEstimator:
    def __init__(self) -> None:
        self._fer = None
        if _HAS_FER:
            try:
                self._fer = FER(mtcnn=False)
            except Exception:
                self._fer = None

        self._face_cascade = None
        self._smile_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            hc_dir = Path(cv2.data.haarcascades)
            face_xml = hc_dir / "haarcascade_frontalface_default.xml"
            smile_xml = hc_dir / "haarcascade_smile.xml"
            if face_xml.exists():
                self._face_cascade = cv2.CascadeClassifier(str(face_xml))
            if smile_xml.exists():
                self._smile_cascade = cv2.CascadeClassifier(str(smile_xml))

    @property
    def backend_name(self) -> str:
        return "fer" if self._fer is not None else "opencv-haar-heuristic"

    def estimate_from_roi(self, roi_bgr: np.ndarray) -> tuple[str, float]:
        """Returns (expression_label, confidence_0_to_1)."""
        if roi_bgr is None or roi_bgr.size == 0:
            return "unknown", 0.0

        h, w = roi_bgr.shape[:2]
        if h < 28 or w < 24:
            return "unknown", 0.0

        # Focus on upper ~55% of person box where head/face typically sits
        head_roi = roi_bgr[0 : max(24, int(h * 0.55)), :]

        if self._fer is not None:
            try:
                rgb = cv2.cvtColor(head_roi, cv2.COLOR_BGR2RGB)
                preds: list[dict[str, Any]] = self._fer.detect_emotions(rgb)
                if preds:
                    emotions = preds[0].get("emotions", {})
                    if emotions:
                        label = max(emotions, key=emotions.get)
                        conf = float(emotions[label])
                        return str(label), round(conf, 2)
            except Exception:
                pass

        if self._face_cascade is None:
            return "unknown", 0.0

        gray = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20)
        )
        if len(faces) == 0:
            return "focused", 0.35

        # Take the largest detected face inside the head region
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        face_gray = gray[fy : fy + fh, fx : fx + fw]
        if face_gray.size == 0:
            return "neutral", 0.3

        if self._smile_cascade is not None:
            lower_face = face_gray[int(fh * 0.5) :, :]
            if lower_face.size > 0:
                smiles = self._smile_cascade.detectMultiScale(
                    lower_face, scaleFactor=1.7, minNeighbors=18, minSize=(14, 10)
                )
                if len(smiles) > 0:
                    return "happy", 0.68

        # Simple contrast / sharpness heuristic on the face region
        lap_var = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
        std_val = float(np.std(face_gray))
        if std_val > 52 and lap_var > 180:
            return "engaged", 0.52
        if std_val < 28:
            return "distracted", 0.40
        return "neutral", 0.48
