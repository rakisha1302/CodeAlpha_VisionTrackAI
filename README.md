<p align="center"><img src="assets/banner.svg" alt="VisionTrack AI banner" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF">
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white">
  <img src="https://img.shields.io/badge/License-MIT-green">
</p>

# 🎯 VisionTrack AI – Object Detection and Tracking

VisionTrack AI is a computer vision application that detects and tracks multiple objects — **people, cars, buses, bicycles** and more — in images and videos using **YOLO** and **OpenCV**, with a polished **Streamlit** dashboard.

## ✨ Features

| Feature | Details |
|---|---|
| 🖼️ Image detection | Bounding boxes, labels, confidence, downloadable result |
| 🎬 Video tracking | Unique IDs per object (ByteTrack / BoT-SORT), motion trails |
| 🔢 Object counting | Unique objects per class, objects per frame, peak count |
| ➖ Virtual line counter | Count objects crossing a line (IN / OUT) |
| 📷 Webcam mode | Live tracking from your camera |
| 📊 Analytics dashboard | Metrics, charts, track log, CSV export |
| ⚡ Configurable | Model size, confidence, IoU, class presets, resize / frame limits |
| 💻 CLI | Batch-process files without the UI |

## 🧱 Tech Stack
Python · Ultralytics YOLOv8 · OpenCV · Streamlit · Pandas · imageio-ffmpeg

## 🚀 Quick Start

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install
pip install -r requirements.txt

# 3. launch the dashboard
streamlit run app.py
```
Or just run `./run.sh` (Linux/macOS) / `run.bat` (Windows).
YOLO weights (`yolov8n.pt`, ~6 MB) download automatically on first run.

### Command line
```bash
python scripts/download_samples.py                        # optional sample images
python cli.py --source samples/bus.jpg --preset traffic
python cli.py --source my_video.mp4 --preset traffic --line 0.55
```
Results are saved in `outputs/`.

### Docker
```bash
docker build -t visiontrack-ai .
docker run -p 8501:8501 visiontrack-ai
```

## 🗂️ Project Structure
```
VisionTrack-AI/
├── app.py                  # Streamlit dashboard
├── cli.py                  # Command-line interface
├── visiontrack/
│   ├── config.py           # models, trackers, class presets
│   ├── detector.py         # YOLO detection + tracking wrapper
│   ├── stats.py            # counting, trails, line crossing, track log
│   ├── annotator.py        # OpenCV drawing (corner boxes, HUD, trails)
│   └── video.py            # video pipeline + H.264 export
├── tests/test_stats.py     # unit tests (pytest)
├── scripts/download_samples.py
├── assets/banner.svg
├── .streamlit/config.toml  # dark theme
├── requirements.txt
├── Dockerfile · run.sh · run.bat
└── LICENSE
```

## 🔍 How It Works
1. **Detect** – YOLO predicts boxes, classes and confidences for every frame.
2. **Track** – ByteTrack / BoT-SORT associates detections across frames → a persistent **ID** per object.
3. **Count** – `TrackingStats` records unique IDs per class and counts line crossings.
4. **Visualise** – `annotator.py` draws boxes, ID chips, trails and a HUD; Streamlit shows analytics.

## 🌍 Real-World Applications
🚦 Traffic monitoring · 🛡️ Smart surveillance · 👥 Crowd counting · 🚗 Vehicle tracking

## 🛠️ Tips
- **Slow on CPU?** Use `YOLOv8n`, lower *Resize width*, or set *Max frames*.
- **Missing objects?** Lower the confidence threshold or pick a larger model.
- **ID switches in crowds?** Try the **BoT-SORT** tracker.
- Run tests: `pip install -r requirements-dev.txt && pytest`

## 🔮 Future Improvements
Speed estimation · region/zone analytics · license-plate reading · custom-trained YOLO models · RTSP/IP-camera streams.

## 📄 License
MIT — free to use for learning and portfolio projects.

---
*Built as part of the CodeAlpha AI internship projects.*
