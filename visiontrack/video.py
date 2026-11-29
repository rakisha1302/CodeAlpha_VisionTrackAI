"""Video pipeline: read -> track -> annotate -> write, plus browser-friendly H.264 transcode."""
from __future__ import annotations

import os
import subprocess
from typing import Callable, Optional, Tuple

import cv2

from .annotator import annotate
from .config import TRAIL_LENGTH
from .detector import VisionTracker
from .stats import TrackingStats


def transcode_h264(path: str) -> str:
    """Re-encode to H.264 so browsers (Streamlit) can play it. Falls back to the original file."""
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        out = os.path.splitext(path)[0] + "_web.mp4"
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", path, "-vcodec", "libx264",
               "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", out]
        subprocess.run(cmd, check=True)
        if os.path.exists(out) and os.path.getsize(out) > 0:
            return out
    except Exception:
        pass
    return path


def process_video(
    src: str,
    dst: str,
    tracker: VisionTracker,
    line_ratio: Optional[float] = None,
    show_trails: bool = True,
    show_labels: bool = True,
    show_conf: bool = True,
    max_width: Optional[int] = 960,
    max_frames: Optional[int] = None,
    on_frame: Optional[Callable] = None,
    on_progress: Optional[Callable[[float], None]] = None,
    preview_every: int = 3,
) -> Tuple[TrackingStats, str]:
    """Run tracking on a video file. Returns (stats, output_path)."""
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {src}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_width / w0) if max_width else 1.0
    w, h = int(w0 * scale) // 2 * 2, int(h0 * scale) // 2 * 2

    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    stats = TrackingStats(fps=fps, line_ratio=line_ratio, trail_length=TRAIL_LENGTH)
    tracker.reset()

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and idx >= max_frames):
                break
            if (frame.shape[1], frame.shape[0]) != (w, h):
                frame = cv2.resize(frame, (w, h))
            dets = tracker.track(frame)
            stats.update(idx, dets, h)
            out = annotate(frame, dets, stats, show_labels, show_conf, show_trails, True, line_ratio)
            writer.write(out)
            if on_frame and idx % preview_every == 0:
                on_frame(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), idx)
            if on_progress and total:
                on_progress(min(1.0, (idx + 1) / total))
            idx += 1
    finally:
        cap.release()
        writer.release()

    return stats, transcode_h264(dst)
