"""YOLO wrapper for single-image detection and multi-object tracking."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .config import DEFAULT_CONF, DEFAULT_IOU
from .stats import Detection


def load_model(model_name: str = "yolov8n.pt"):
    """Load a YOLO model (weights are downloaded automatically on first run)."""
    from ultralytics import YOLO  # lazy import keeps the rest of the package light

    return YOLO(model_name)


class VisionTracker:
    def __init__(
        self,
        model=None,
        model_name: str = "yolov8n.pt",
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        classes: Optional[Sequence[int]] = None,
        tracker: str = "bytetrack.yaml",
        device: Optional[str] = None,
    ):
        self.model = model if model is not None else load_model(model_name)
        self.conf = conf
        self.iou = iou
        self.classes = list(classes) if classes else None
        self.tracker = tracker
        self.device = device

    @property
    def class_names(self) -> dict:
        return self.model.names

    def reset(self) -> None:
        """Forget all tracks (call before starting a new video)."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            predictor.trackers = []
        self.model.predictor = None

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Stateless detection (images). No track IDs."""
        res = self.model.predict(
            frame, conf=self.conf, iou=self.iou, classes=self.classes, device=self.device, verbose=False
        )[0]
        return self._parse(res)

    def track(self, frame: np.ndarray) -> List[Detection]:
        """Stateful tracking (video frames). Keeps IDs between calls."""
        res = self.model.track(
            frame, persist=True, conf=self.conf, iou=self.iou, classes=self.classes,
            tracker=self.tracker, device=self.device, verbose=False,
        )[0]
        return self._parse(res)

    def _parse(self, res) -> List[Detection]:
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(cls)
        names = self.model.names
        return [
            Detection(ids[i], int(cls[i]), names[int(cls[i])], float(conf[i]), tuple(int(v) for v in xyxy[i]))
            for i in range(len(cls))
        ]
