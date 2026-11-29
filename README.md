# 🎯 VisionTrack AI – Intelligent Object Detection & Tracking

<p align="center">
  <img src="assets/banner.svg" alt="VisionTrack AI Banner" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF">
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white">
  <img src="https://img.shields.io/badge/License-MIT-green">
  <img src="https://img.shields.io/badge/Internship-CodeAlpha-orange">
</p>

<h3 align="center">🚀 See. Detect. Track. Analyze.</h3>

<p align="center">
  An AI-powered computer vision platform for detecting, tracking, and analyzing multiple objects in images and videos using YOLO and OpenCV.
</p>

<p align="center">
  <a href="https://codealphavisiontrackaigit.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀%20LIVE%20DEMO-Launch%20VisionTrack%20AI-6C3BAA?style=for-the-badge" alt="Live Demo">
  </a>
</p>

---

## 🌍 Live Application

Experience VisionTrack AI directly in your browser:

**[🎯 Launch VisionTrack AI – Live Demo](https://codealphavisiontrackaigit.streamlit.app/)**

## 📌 Project Overview

**VisionTrack AI** is an intelligent computer vision application developed using Python, YOLO, OpenCV, and Streamlit.

The platform detects and tracks multiple objects, including people, cars, buses, bicycles, and other supported object classes in images and videos.

It combines AI-powered object detection with multi-object tracking and analytics through an interactive Streamlit dashboard.

## ✨ Key Features

| Feature | Description |
|---|---|
| 🖼️ Image Detection | Detects objects with bounding boxes, labels, and confidence scores |
| 🎬 Video Tracking | Tracks objects using ByteTrack and BoT-SORT |
| 🔢 Object Counting | Counts unique objects and displays class-based statistics |
| ➖ Virtual Line Counter | Tracks objects crossing a virtual line |
| 📷 Webcam Mode | Supports live camera-based object tracking |
| 📊 Analytics Dashboard | Displays metrics, charts, and tracking logs |
| 📁 CSV Export | Exports tracking analytics |
| ⚙️ Configurable Settings | Adjusts model size, confidence, IoU, and tracking parameters |
| 💻 Command-Line Interface | Supports batch processing through CLI |

## 🛠️ Technology Stack

- **Python** – Core programming language
- **Ultralytics YOLOv8** – Object detection and tracking
- **OpenCV** – Image and video processing
- **Streamlit** – Interactive dashboard
- **Pandas** – Data analysis and reporting
- **NumPy** – Numerical processing
- **imageio-ffmpeg** – Video processing support

## 📂 Project Structure

```text
VisionTrack-AI/
│
├── app.py
├── cli.py
├── requirements.txt
│
├── visiontrack/
│   ├── config.py
│   ├── detector.py
│   ├── stats.py
│   ├── annotator.py
│   └── video.py
│
├── tests/
│   └── test_stats.py
│
├── scripts/
│   └── download_samples.py
│
├── assets/
│   └── banner.svg
│
├── .streamlit/
│   └── config.toml
│
├── Dockerfile
├── run.sh
├── run.bat
├── LICENSE
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rakisha1302/CodeAlpha_VisionTrackAI.git
```

### 2. Navigate to the project folder

```bash
cd CodeAlpha_VisionTrackAI
```

### 3. Create a virtual environment (optional)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 💻 Command-Line Usage

Download optional sample images:

```bash
python scripts/download_samples.py
```

Run object detection:

```bash
python cli.py --source samples/bus.jpg --preset traffic
```

Run video processing:

```bash
python cli.py --source my_video.mp4 --preset traffic --line 0.55
```

Processed results are saved in the `outputs/` directory.

## 🐳 Docker Support

Build the Docker image:

```bash
docker build -t visiontrack-ai .
```

Run the application:

```bash
docker run -p 8501:8501 visiontrack-ai
```

## 🔍 How It Works

1. **Detection:** YOLO identifies objects and predicts their bounding boxes, classes, and confidence scores.
2. **Tracking:** ByteTrack or BoT-SORT associates detections across video frames and maintains object IDs.
3. **Counting:** Tracking statistics record unique objects, class-based counts, and virtual line crossings.
4. **Visualization:** OpenCV draws bounding boxes, labels, tracking IDs, motion trails, and other visual elements.
5. **Analytics:** Streamlit displays tracking metrics, charts, and downloadable reports.

## 🌐 Real-World Applications

- 🚦 Traffic monitoring
- 👥 Crowd counting
- 🚗 Vehicle tracking
- 🏙️ Smart city analytics
- 📊 Object movement analysis
- 🛡️ Computer vision monitoring systems

## 🛠️ Performance Tips

- Use YOLOv8n for faster processing on CPU.
- Reduce resize width to improve processing speed.
- Adjust confidence thresholds to change detection sensitivity.
- Use BoT-SORT when experimenting with tracking in crowded scenes.
- Limit the maximum number of frames for longer videos.

## 🔮 Future Enhancements

- Object speed estimation
- Region and zone-based analytics
- Custom-trained YOLO models
- RTSP and IP camera integration
- Advanced traffic analytics

## 🎓 CodeAlpha Internship

| Detail | Information |
|---|---|
| Organization | CodeAlpha |
| Program | Artificial Intelligence Internship |
| Project | VisionTrack AI |
| Domain | Computer Vision |

## 👩‍💻 Developer

**Rakisha R.**

- GitHub: [@rakisha1302](https://github.com/rakisha1302)
- Repository: [CodeAlpha_VisionTrackAI](https://github.com/rakisha1302/CodeAlpha_VisionTrackAI)
- Live Demo: [VisionTrack AI](https://codealphavisiontrackaigit.streamlit.app/)

## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

---

<p align="center">
  <strong>🎯 VisionTrack AI</strong><br>
  Intelligent Vision. Smarter Tracking. Better Insights.
  <br><br>
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>
