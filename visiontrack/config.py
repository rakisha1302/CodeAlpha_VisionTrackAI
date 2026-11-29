"""Central configuration: models, class presets and defaults."""

# Ultralytics downloads these automatically on first use.
MODELS = {
    "YOLOv8n  (fastest)": "yolov8n.pt",
    "YOLOv8s  (balanced)": "yolov8s.pt",
    "YOLOv8m  (accurate)": "yolov8m.pt",
    "YOLOv8l  (very accurate)": "yolov8l.pt",
}

TRACKERS = {
    "ByteTrack (fast, robust)": "bytetrack.yaml",
    "BoT-SORT (better re-ID)": "botsort.yaml",
}

# COCO class ids
CLASS_PRESETS = {
    "Traffic (person, bicycle, car, motorcycle, bus, truck)": [0, 1, 2, 3, 5, 7],
    "Pedestrians & crowds (person)": [0],
    "Vehicles only (car, motorcycle, bus, truck)": [2, 3, 5, 7],
    "Everything (80 COCO classes)": None,
}

DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.50
TRAIL_LENGTH = 30
APP_NAME = "VisionTrack AI"
