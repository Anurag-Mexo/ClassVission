"""YOLOv8-pose on ONNX Runtime: same weights as the PyTorch model, without PyTorch."""

from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort


class PoseModel:
    def __init__(self, path: str) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False  # hand memory back between frames
        self._session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def __call__(self, frame: np.ndarray, conf: float, imgsz: int) -> tuple[np.ndarray, np.ndarray]:
        """Return person boxes (N, 4) as xyxy and keypoints (N, 17, 3), in frame pixels."""
        h, w = frame.shape[:2]
        imgsz = -(-imgsz // 32) * 32
        scale = min(imgsz / h, imgsz / w)
        nw, nh = round(w * scale), round(h * scale)
        dw, dh = ((-nw) % 32) / 2, ((-nh) % 32) / 2
        img = frame if (nw, nh) == (w, h) else cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = round(dh - 0.1), round(dw - 0.1)
        img = cv2.copyMakeBorder(img, top, round(dh + 0.1), left, round(dw + 0.1),
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        pred = self._session.run(None, {self._input: blob})[0][0].T  # (anchors, 56)
        pred = pred[pred[:, 4] > conf]
        if not len(pred):
            return np.empty((0, 4)), np.empty((0, 17, 3))
        xywh = pred[:, :4].copy()
        xywh[:, :2] -= xywh[:, 2:] / 2
        keep = np.asarray(
            cv2.dnn.NMSBoxes(xywh.tolist(), pred[:, 4].tolist(), conf, 0.65),
            dtype=np.int64,
        ).reshape(-1)
        if keep.size == 0:
            return np.empty((0, 4)), np.empty((0, 17, 3))
        boxes = np.concatenate([xywh[keep, :2], xywh[keep, :2] + xywh[keep, 2:]], axis=1)
        boxes = (boxes - [left, top, left, top]) / scale
        boxes = np.clip(boxes, 0, [w, h, w, h])
        kpts = pred[keep, 5:].reshape(-1, 17, 3).copy()
        kpts[..., :2] = (kpts[..., :2] - [left, top]) / scale
        return boxes, kpts
