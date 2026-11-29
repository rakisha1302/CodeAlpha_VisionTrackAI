"""Command-line interface:  python cli.py --source samples/traffic.mp4 --preset traffic"""
import argparse
import os

import cv2

from visiontrack.annotator import annotate
from visiontrack.config import CLASS_PRESETS
from visiontrack.detector import VisionTracker
from visiontrack.video import process_video

PRESETS = {"traffic": 0, "people": 1, "vehicles": 2, "all": 3}


def main():
    p = argparse.ArgumentParser(description="VisionTrack AI - detect & track objects")
    p.add_argument("--source", required=True, help="image or video path")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--preset", choices=PRESETS, default="traffic")
    p.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    p.add_argument("--line", type=float, default=None, help="counting line position 0-1 (video only)")
    p.add_argument("--out", default="outputs")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    classes = list(CLASS_PRESETS.values())[PRESETS[a.preset]]
    vt = VisionTracker(model_name=a.model, conf=a.conf, classes=classes, tracker=a.tracker)
    name = os.path.splitext(os.path.basename(a.source))[0]

    if a.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        img = cv2.imread(a.source)
        dets = vt.detect(img)
        out = os.path.join(a.out, f"{name}_detected.jpg")
        cv2.imwrite(out, annotate(img, dets))
        print(f"Detected {len(dets)} objects -> {out}")
    else:
        stats, out = process_video(a.source, os.path.join(a.out, f"{name}_tracked.mp4"), vt, line_ratio=a.line,
                                   on_progress=lambda p: print(f"\r{p:6.1%}", end=""))
        print(f"\nFrames: {stats.frames} | Unique objects: {stats.total_unique}")
        for k, v in stats.unique_counts().items():
            print(f"  {k:<12}{v}")
        if a.line is not None:
            print(f"Line crossings  IN={sum(stats.line_in.values())}  OUT={sum(stats.line_out.values())}")
        print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
