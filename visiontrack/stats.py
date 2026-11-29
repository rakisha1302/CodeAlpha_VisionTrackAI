"""Pure-Python tracking statistics (no deep-learning dependency, easy to test)."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class Detection:
    track_id: Optional[int]
    class_id: int
    label: str
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2


class TrackingStats:
    """Accumulates counts, trails, line crossings and per-track history."""

    def __init__(self, fps: float = 30.0, line_ratio: Optional[float] = None, trail_length: int = 30):
        self.fps = fps if fps and fps > 0 else 30.0
        self.line_ratio = line_ratio  # 0..1 of frame height; None = disabled
        self.trail_length = trail_length
        self.frames = 0
        self.unique_ids: Dict[str, set] = defaultdict(set)
        self.tracks: Dict[int, dict] = {}
        self.per_frame: List[dict] = []
        self.trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=trail_length))
        self.line_in: Counter = Counter()
        self.line_out: Counter = Counter()
        self._last_side: Dict[int, int] = {}
        self.peak_in_frame = 0

    # ------------------------------------------------------------------ update
    def update(self, frame_idx: int, detections: List[Detection], frame_height: int) -> None:
        self.frames += 1
        counts = Counter(d.label for d in detections)
        self.peak_in_frame = max(self.peak_in_frame, len(detections))
        row = {"frame": frame_idx, "time_s": round(frame_idx / self.fps, 3), "total": len(detections)}
        row.update(counts)
        self.per_frame.append(row)

        line_y = int(self.line_ratio * frame_height) if self.line_ratio is not None else None

        for d in detections:
            if d.track_id is None:
                continue
            tid = d.track_id
            self.unique_ids[d.label].add(tid)
            t = self.tracks.setdefault(
                tid,
                {"track_id": tid, "label": d.label, "first_frame": frame_idx, "last_frame": frame_idx,
                 "max_conf": d.confidence, "_conf_sum": 0.0, "_n": 0},
            )
            t["last_frame"] = frame_idx
            t["max_conf"] = max(t["max_conf"], d.confidence)
            t["_conf_sum"] += d.confidence
            t["_n"] += 1
            self.trails[tid].append(d.center)

            if line_y is not None:
                side = 1 if d.center[1] > line_y else -1
                prev = self._last_side.get(tid)
                if prev is not None and prev != side:
                    (self.line_in if side > 0 else self.line_out)[d.label] += 1
                self._last_side[tid] = side

    # ----------------------------------------------------------------- summary
    @property
    def total_unique(self) -> int:
        return len(self.tracks)

    def unique_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in sorted(self.unique_ids.items(), key=lambda kv: -len(kv[1]))}

    def track_records(self) -> List[dict]:
        out = []
        for t in sorted(self.tracks.values(), key=lambda x: x["track_id"]):
            frames = t["last_frame"] - t["first_frame"] + 1
            out.append({
                "track_id": t["track_id"],
                "label": t["label"],
                "first_frame": t["first_frame"],
                "last_frame": t["last_frame"],
                "visible_seconds": round(frames / self.fps, 2),
                "avg_confidence": round(t["_conf_sum"] / max(t["_n"], 1), 3),
                "max_confidence": round(t["max_conf"], 3),
            })
        return out

    def frame_records(self) -> List[dict]:
        return self.per_frame
