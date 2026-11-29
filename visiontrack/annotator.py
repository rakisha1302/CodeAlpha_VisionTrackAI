"""Beautiful OpenCV drawing: corner boxes, ID chips, motion trails, HUD, counting line."""
from __future__ import annotations

import colorsys
from typing import List, Optional

import cv2
import numpy as np

from .stats import Detection, TrackingStats

FONT = cv2.FONT_HERSHEY_SIMPLEX


def color_for(index: int) -> tuple:
    """Deterministic vivid BGR colour per class / track id (golden-ratio hue walk)."""
    h = (index * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def _corner_box(img, box, color, thickness=2):
    x1, y1, x2, y2 = box
    L = max(10, int(0.22 * min(x2 - x1, y2 - y1)))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * L, cy), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), color, thickness + 1, cv2.LINE_AA)


def _chip(img, text, org, color, scale=0.5):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org
    y = max(y, th + 8)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 8, y), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    txt_color = (20, 20, 20) if lum > 140 else (255, 255, 255)
    cv2.putText(img, text, (x + 4, y - 5), FONT, scale, txt_color, 1, cv2.LINE_AA)


def _hud(img, detections: List[Detection], stats: Optional[TrackingStats]):
    counts = {}
    for d in detections:
        counts[d.label] = counts.get(d.label, 0) + 1
    lines = [("VisionTrack AI", (255, 229, 0)), (f"In frame: {len(detections)}", (255, 255, 255))]
    for label, n in sorted(counts.items(), key=lambda kv: -kv[1])[:4]:
        lines.append((f"  {label}: {n}", (210, 210, 210)))
    if stats is not None and stats.total_unique:
        lines.append((f"Unique tracked: {stats.total_unique}", (180, 255, 180)))
    pad, lh = 10, 22
    w = 220
    h = pad * 2 + lh * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (10 + w, 10 + h), (20, 16, 11), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    cv2.rectangle(img, (10, 10), (10 + 4, 10 + h), (255, 229, 0), -1)
    for i, (txt, col) in enumerate(lines):
        scale = 0.62 if i == 0 else 0.52
        cv2.putText(img, txt, (24, 10 + pad + lh * (i + 1) - 6), FONT, scale, col, 1, cv2.LINE_AA)


def annotate(
    frame: np.ndarray,
    detections: List[Detection],
    stats: Optional[TrackingStats] = None,
    show_labels: bool = True,
    show_conf: bool = True,
    show_trails: bool = True,
    show_hud: bool = True,
    line_ratio: Optional[float] = None,
) -> np.ndarray:
    """Return a new BGR frame with all overlays drawn."""
    img = frame.copy()
    h, w = img.shape[:2]

    if show_trails and stats is not None:
        for d in detections:
            if d.track_id is None:
                continue
            pts = list(stats.trails.get(d.track_id, []))
            col = color_for(d.track_id)
            for i in range(1, len(pts)):
                thick = max(1, int(1 + 3 * i / len(pts)))
                cv2.line(img, pts[i - 1], pts[i], col, thick, cv2.LINE_AA)

    if line_ratio is not None:
        y = int(line_ratio * h)
        cv2.line(img, (0, y), (w, y), (0, 200, 255), 2, cv2.LINE_AA)
        if stats is not None:
            tin, tout = sum(stats.line_in.values()), sum(stats.line_out.values())
            _chip(img, f"IN {tin}  |  OUT {tout}", (w - 190, y - 4), (0, 200, 255), 0.55)

    for d in detections:
        col = color_for(d.track_id if d.track_id is not None else d.class_id)
        _corner_box(img, d.box, col)
        if show_labels:
            text = d.label if d.track_id is None else f"{d.label} #{d.track_id}"
            if show_conf:
                text += f" {d.confidence:.0%}"
            _chip(img, text, (d.box[0], d.box[1]), col)

    if show_hud:
        _hud(img, detections, stats)
    return img
