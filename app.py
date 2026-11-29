
"""
VISIONTRACK AI - Internship Project
Intelligent Object Detection, Multi-Object Tracking
and Real-Time Visual Analytics.

Run:
python -m streamlit run app.py
"""

import os
import time
import tempfile
from io import BytesIO
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from visiontrack.annotator import annotate
from visiontrack.config import (
    CLASS_PRESETS,
    DEFAULT_CONF,
    DEFAULT_IOU,
    MODELS,
    TRACKERS,
    TRAIL_LENGTH,
)
from visiontrack.detector import VisionTracker, load_model
from visiontrack.stats import TrackingStats
from visiontrack.video import process_video


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VisionTrack AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1020;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background-color: #101a30;
    border-right: 1px solid #263858;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172641, #101b31);
    border: 1px solid #284365;
    border-radius: 15px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #36d9f5;
    font-weight: 800;
}

[data-testid="stMetricLabel"] {
    color: #bdcbe0;
}

[data-testid="stFileUploader"] {
    background: #14223b;
    border: 1px dashed #3288c9;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid #293d5e;
}

[data-testid="stDataFrame"] {
    border: 1px solid #293d5e;
    border-radius: 12px;
}

.hero {
    background: linear-gradient(
        120deg,
        #101f46,
        #24206b,
        #007d9c
    );
    border: 1px solid #31558b;
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 850;
    margin: 0;
}

.hero p {
    color: #c9eaff;
    font-size: 16px;
    margin-top: 10px;
}

.tag {
    display: inline-block;
    padding: 6px 13px;
    margin: 5px 5px 0 0;
    border-radius: 20px;
    background: rgba(255,255,255,.14);
    color: white;
    font-size: 12px;
}

.section-title {
    color: #42d9ef;
    font-size: 23px;
    font-weight: 750;
    margin-top: 15px;
}

.info-card {
    background: #14223b;
    border: 1px solid #2c4265;
    padding: 20px;
    border-radius: 15px;
    min-height: 145px;
    margin-bottom: 15px;
}

.info-card h4 {
    color: #42d9ef;
}

.info-card p {
    color: #bdcbe0;
    font-size: 13px;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #00aeca, #326bff);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border: 1px solid #41e5ff;
    color: white;
}

.small-text {
    color: #9aabc8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HERO BANNER
# ============================================================

st.markdown("""
<div class="hero">
    <h1>🎯 VisionTrack AI</h1>
    <p>
        Intelligent Object Detection, Multi-Object Tracking
        and Real-Time Visual Analytics Platform.
    </p>
    <div>
        <span class="tag">YOLO AI</span>
        <span class="tag">ByteTrack</span>
        <span class="tag">BoT-SORT</span>
        <span class="tag">OpenCV</span>
        <span class="tag">Smart Analytics</span>
        <span class="tag">Computer Vision</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "image_result" not in st.session_state:
    st.session_state.image_result = None

if "video_result" not in st.session_state:
    st.session_state.video_result = None

if "webcam_result" not in st.session_state:
    st.session_state.webcam_result = None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def add_history(filename, media_type, object_count, duration):

    record = {
        "File": filename,
        "Type": media_type,
        "Objects Detected": int(object_count),
        "Processing Time (seconds)": round(float(duration), 3),
        "Date": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
    }

    st.session_state.history.insert(0, record)
    st.session_state.history = st.session_state.history[:100]


def dataframe_csv(dataframe):

    return dataframe.to_csv(
        index=False
    ).encode("utf-8")


def make_detection_dataframe(detections):

    records = []

    for d in detections:

        records.append({
            "Object": d.label,
            "Confidence": round(float(d.confidence), 4),
            "X1": int(d.box[0]),
            "Y1": int(d.box[1]),
            "X2": int(d.box[2]),
            "Y2": int(d.box[3]),
        })

    return pd.DataFrame(records)


def get_image_bytes(image_array):

    buffer = BytesIO()

    Image.fromarray(image_array).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(
    show_spinner="Loading YOLO AI model..."
)
def get_model(model_path):

    return load_model(model_path)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🎯 VisionTrack AI")
    st.caption("INTELLIGENT VISION PLATFORM")

    st.divider()

    page = st.radio(
        "MAIN NAVIGATION",
        [
            "🏠 Dashboard",
            "🖼️ Image Detection",
            "🎬 Video Tracking",
            "📷 Webcam Detection",
            "📊 Analytics",
            "📁 Reports & History",
            "⚙️ Settings",
            "ℹ️ About Project",
        ],
    )

    st.divider()

    st.markdown("### AI Configuration")

    model_label = st.selectbox(
        "YOLO Model",
        list(MODELS.keys()),
        index=0,
    )

    preset_label = st.selectbox(
        "Detection Category",
        list(CLASS_PRESETS.keys()),
        index=0,
    )

    conf = st.slider(
        "Confidence Threshold",
        0.05,
        0.95,
        float(DEFAULT_CONF),
        0.05,
    )

    iou = st.slider(
        "IoU Threshold",
        0.10,
        0.95,
        float(DEFAULT_IOU),
        0.05,
    )

    st.divider()

    st.markdown("### Tracking Configuration")

    tracker_label = st.selectbox(
        "Tracking Algorithm",
        list(TRACKERS.keys()),
    )

    show_labels = st.checkbox(
        "Show Object Labels",
        True,
    )

    show_conf = st.checkbox(
        "Show Confidence Score",
        True,
    )

    show_trails = st.checkbox(
        "Show Motion Trails",
        True,
    )

    use_line = st.checkbox(
        "Enable Virtual Counting Line",
        False,
    )

    line_pos = st.slider(
        "Counting Line Position (%)",
        10,
        90,
        55,
        5,
        disabled=not use_line,
    )

    st.divider()

    st.caption("VISIONTRACK AI | INTERNSHIP PROJECT")


# ============================================================
# DETECTOR INITIALIZATION
# ============================================================

try:

    # Step 1: Get the actual model path.
    model_path = MODELS[model_label]

    # Step 2: Load the model.
    model = get_model(model_path)

    # Step 3: Pass the actual tracker configuration ONCE.
    # Do NOT use TRACKERS[tracker_path] again.
    vt = VisionTracker(
        model=model,
        conf=conf,
        iou=iou,
        classes=CLASS_PRESETS[preset_label],
        tracker=TRACKERS[tracker_label],
    )

except Exception as error:

    st.error(
        f"AI Model initialization failed: {error}"
    )

    st.warning(
        "Please verify the model filenames in "
        "visiontrack/config.py and the tracker settings."
    )

    st.stop()


line_ratio = line_pos / 100 if use_line else None


# ============================================================
# TRACKING SUMMARY
# ============================================================

def show_tracking_summary(stats):

    st.markdown(
        '<div class="section-title">📊 Tracking Overview</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Frames Processed",
        f"{stats.frames:,}",
    )

    c2.metric(
        "Unique Objects",
        stats.total_unique,
    )

    c3.metric(
        "Peak Objects",
        stats.peak_in_frame,
    )

    if line_ratio is not None:

        c4.metric(
            "IN / OUT",
            f"{sum(stats.line_in.values())} / "
            f"{sum(stats.line_out.values())}",
        )

    else:

        duration = (
            stats.frames / stats.fps
            if stats.fps > 0 else 0
        )

        c4.metric(
            "Duration",
            f"{duration:.1f}s",
        )

    st.divider()

    left, right = st.columns(2)

    counts = stats.unique_counts()

    with left:

        st.subheader("Unique Objects by Class")

        if counts:

            st.bar_chart(
                pd.Series(counts, name="Objects")
            )

        else:

            st.info("No tracked objects found.")

    with right:

        st.subheader("Objects Per Frame")

        frame_df = pd.DataFrame(
            stats.frame_records()
        )

        if (
            not frame_df.empty
            and "time_s" in frame_df.columns
            and "total" in frame_df.columns
        ):

            st.line_chart(
                frame_df.set_index("time_s")["total"]
            )

        else:

            st.info("No frame information available.")

    st.divider()

    st.subheader("Tracking Records")

    tracks = pd.DataFrame(
        stats.track_records()
    )

    if not tracks.empty:

        st.dataframe(
            tracks,
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            "⬇️ Download Tracking CSV",
            dataframe_csv(tracks),
            "VisionTrack_Tracking_Records.csv",
            "text/csv",
            key="tracking_csv",
        )

    else:

        st.info("No tracking records available.")


# ============================================================
# 1. DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">Welcome to VisionTrack AI</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Your centralized workspace for intelligent "
        "computer vision, object recognition and tracking."
    )

    history = st.session_state.history

    total_sessions = len(history)

    total_objects = sum(
        item["Objects Detected"]
        for item in history
    )

    image_sessions = sum(
        item["Type"] == "Image"
        for item in history
    )

    video_sessions = sum(
        item["Type"] == "Video"
        for item in history
    )

    webcam_sessions = sum(
        item["Type"] == "Webcam"
        for item in history
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Sessions", total_sessions)
    c2.metric("Objects Detected", total_objects)
    c3.metric("Image Sessions", image_sessions)
    c4.metric("Video Sessions", video_sessions)

    st.divider()

    st.markdown(
        '<div class="section-title">🚀 Platform Modules</div>',
        unsafe_allow_html=True,
    )

    cards = [
        (
            "🖼️ Image Detection",
            "Identify objects in uploaded images using YOLO AI."
        ),
        (
            "🎬 Video Tracking",
            "Track objects across frames with unique IDs."
        ),
        (
            "📷 Webcam Detection",
            "Capture camera images and perform object detection."
        ),
        (
            "📊 Analytics",
            "Analyze detection activity and object distribution."
        ),
        (
            "📁 Reports",
            "Export processing reports in CSV and JSON formats."
        ),
        (
            "⚙️ Settings",
            "Configure detection and tracking parameters."
        ),
    ]

    columns = st.columns(3)

    for index, (title, description) in enumerate(cards):

        with columns[index % 3]:

            st.markdown(
                f"""
                <div class="info-card">
                    <h4>{title}</h4>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    st.subheader("Recent Processing Activity")

    if history:

        st.dataframe(
            pd.DataFrame(history).head(5),
            width="stretch",
            hide_index=True,
        )

    else:

        st.info(
            "No processing activity yet. "
            "Start with Image Detection or Video Tracking."
        )

    st.caption(
        f"Webcam processing sessions: {webcam_sessions}"
    )


# ============================================================
# 2. IMAGE DETECTION
# ============================================================

elif page == "🖼️ Image Detection":

    st.title("🖼️ Intelligent Image Detection")

    st.caption(
        "Upload an image to identify and analyze objects."
    )

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="image_upload",
    )

    if uploaded_image is not None:

        image_bytes = np.frombuffer(
            uploaded_image.getvalue(),
            np.uint8,
        )

        bgr = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR,
        )

        if bgr is None:

            st.error("Unable to read this image.")

        else:

            st.caption(
                f"File: {uploaded_image.name} | "
                f"Resolution: {bgr.shape[1]} × {bgr.shape[0]}"
            )

            if st.button(
                "🚀 Analyze Image",
                type="primary",
                use_container_width=True,
            ):

                with st.spinner("Detecting objects..."):

                    start = time.time()

                    detections = vt.detect(bgr)

                    elapsed = time.time() - start

                    output = annotate(
                        bgr,
                        detections,
                        None,
                        show_labels,
                        show_conf,
                        False,
                        True,
                    )

                    if output is None:

                        st.error("Image annotation failed.")

                    else:

                        original_rgb = cv2.cvtColor(
                            bgr,
                            cv2.COLOR_BGR2RGB,
                        )

                        detected_rgb = cv2.cvtColor(
                            output,
                            cv2.COLOR_BGR2RGB,
                        )

                        st.session_state.image_result = {
                            "name": uploaded_image.name,
                            "original": get_image_bytes(original_rgb),
                            "detected": get_image_bytes(detected_rgb),
                            "detections": [
                                {
                                    "label": d.label,
                                    "confidence": float(d.confidence),
                                    "box": [
                                        int(v) for v in d.box
                                    ],
                                }
                                for d in detections
                            ],
                            "elapsed": elapsed,
                            "width": bgr.shape[1],
                            "height": bgr.shape[0],
                        }

                        add_history(
                            uploaded_image.name,
                            "Image",
                            len(detections),
                            elapsed,
                        )

            result = st.session_state.image_result

            if (
                result is not None
                and result["name"] == uploaded_image.name
            ):

                st.divider()

                st.subheader("Detection Results")

                a, b = st.columns(2, gap="large")

                with a:

                    st.image(
                        result["original"],
                        caption="Original Image",
                        width="stretch",
                    )

                with b:

                    st.image(
                        result["detected"],
                        caption="Detected Objects",
                        width="stretch",
                    )

                st.divider()

                m1, m2, m3, m4 = st.columns(4)

                m1.metric(
                    "Objects Found",
                    len(result["detections"]),
                )

                m2.metric(
                    "Different Classes",
                    len({
                        d["label"]
                        for d in result["detections"]
                    }),
                )

                m3.metric(
                    "Inference Time",
                    f"{result['elapsed'] * 1000:.1f} ms",
                )

                m4.metric(
                    "Image Resolution",
                    f"{result['width']} × {result['height']}",
                )

                df = pd.DataFrame(
                    result["detections"]
                )

                st.divider()

                st.subheader("Object Detection Details")

                if not df.empty:

                    left, right = st.columns(2)

                    with left:

                        st.bar_chart(
                            df["label"].value_counts()
                        )

                    with right:

                        st.dataframe(
                            df,
                            width="stretch",
                            hide_index=True,
                        )

                    st.download_button(
                        "⬇️ Download Detection CSV",
                        dataframe_csv(df),
                        "VisionTrack_Image_Detections.csv",
                        "text/csv",
                        key="image_csv",
                    )

                else:

                    st.info(
                        "No objects detected. Try lowering "
                        "the confidence threshold."
                    )

                st.divider()

                st.subheader("Download Results")

                d1, d2 = st.columns(2)

                with d1:

                    st.download_button(
                        "⬇️ Download Original Image",
                        result["original"],
                        "VisionTrack_Original.png",
                        "image/png",
                        key="original_download",
                        use_container_width=True,
                    )

                with d2:

                    st.download_button(
                        "⬇️ Download Detected Image",
                        result["detected"],
                        "VisionTrack_Detected.png",
                        "image/png",
                        key="detected_download",
                        use_container_width=True,
                    )


# ============================================================
# 3. VIDEO TRACKING
# ============================================================

elif page == "🎬 Video Tracking":

    st.title("🎬 Advanced Video Tracking")

    st.caption(
        "Detect, track, count and analyze objects in uploaded videos."
    )

    video_upload = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload",
    )

    with st.expander("Advanced Video Processing"):

        max_width = st.select_slider(
            "Processing Width",
            options=[480, 640, 960, 1280, 1920],
            value=960,
        )

        max_frames = st.number_input(
            "Maximum Frames (0 = All)",
            min_value=0,
            max_value=100000,
            value=0,
            step=100,
        )

    if video_upload is not None:

        st.video(video_upload.getvalue())

        if st.button(
            "🚀 Start AI Video Tracking",
            type="primary",
            use_container_width=True,
        ):

            temp_input = None
            temp_output = None

            try:

                suffix = os.path.splitext(
                    video_upload.name
                )[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix,
                ) as tmp:

                    tmp.write(video_upload.getvalue())
                    temp_input = tmp.name

                temp_output = os.path.join(
                    tempfile.gettempdir(),
                    f"visiontrack_{time.time_ns()}.mp4",
                )

                progress = st.progress(
                    0.0,
                    text="Initializing tracking...",
                )

                preview = st.empty()

                start = time.time()

                stats, final_path = process_video(
                    temp_input,
                    temp_output,
                    vt,
                    line_ratio=line_ratio,
                    show_trails=show_trails,
                    show_labels=show_labels,
                    show_conf=show_conf,
                    max_width=max_width,
                    max_frames=int(max_frames) or None,
                    on_frame=lambda frame, idx: preview.image(
                        frame,
                        caption=f"Processing frame {idx}",
                        width="stretch",
                    ),
                    on_progress=lambda value: progress.progress(
                        min(max(float(value), 0.0), 1.0),
                        text=f"Tracking progress: {value:.0%}",
                    ),
                )

                elapsed = time.time() - start

                if not final_path or not os.path.exists(final_path):

                    raise FileNotFoundError(
                        "Processed video was not generated."
                    )

                with open(final_path, "rb") as file:

                    video_data = file.read()

                if not video_data:

                    raise ValueError(
                        "Generated video file is empty."
                    )

                st.session_state.video_result = {
                    "name": video_upload.name,
                    "video": video_data,
                    "stats": stats,
                    "elapsed": elapsed,
                }

                add_history(
                    video_upload.name,
                    "Video",
                    stats.total_unique,
                    elapsed,
                )

                progress.empty()
                preview.empty()

                st.success(
                    f"Completed! Tracked {stats.total_unique} "
                    f"unique objects across {stats.frames} frames."
                )

            except Exception as error:

                st.error(
                    f"Video processing failed: {error}"
                )

            finally:

                for path in (temp_input, temp_output):

                    if path and os.path.exists(path):

                        try:
                            os.remove(path)
                        except OSError:
                            pass

    result = st.session_state.video_result

    if result is not None:

        st.divider()

        st.subheader("Processed Video")

        st.video(result["video"])

        st.download_button(
            "⬇️ Download Tracked Video",
            result["video"],
            "VisionTrack_AI_Output.mp4",
            "video/mp4",
            key="video_download",
            use_container_width=True,
        )

        st.divider()

        show_tracking_summary(result["stats"])


# ============================================================
# 4. WEBCAM DETECTION
# ============================================================

elif page == "📷 Webcam Detection":

    st.title("📷 Webcam Intelligence")

    st.caption(
        "Capture an image from your camera and detect objects."
    )

    st.info(
        "This module uses your browser camera to capture images. "
        "It does not require the server to access your laptop camera."
    )

    camera_image = st.camera_input(
        "Capture an image"
    )

    if camera_image is not None:

        if st.button(
            "🔍 Analyze Camera Image",
            type="primary",
            use_container_width=True,
        ):

            try:

                image = Image.open(
                    camera_image
                ).convert("RGB")

                rgb = np.array(image)

                bgr = cv2.cvtColor(
                    rgb,
                    cv2.COLOR_RGB2BGR,
                )

                start = time.time()

                detections = vt.detect(bgr)

                elapsed = time.time() - start

                output = annotate(
                    bgr,
                    detections,
                    None,
                    show_labels,
                    show_conf,
                    False,
                    True,
                )

                if output is None:

                    st.error("Camera annotation failed.")

                else:

                    output_rgb = cv2.cvtColor(
                        output,
                        cv2.COLOR_BGR2RGB,
                    )

                    st.session_state.webcam_result = {
                        "image": get_image_bytes(output_rgb),
                        "detections": [
                            {
                                "label": d.label,
                                "confidence": float(d.confidence),
                                "box": [
                                    int(v) for v in d.box
                                ],
                            }
                            for d in detections
                        ],
                        "elapsed": elapsed,
                    }

                    add_history(
                        "Camera Capture",
                        "Webcam",
                        len(detections),
                        elapsed,
                    )

            except Exception as error:

                st.error(
                    f"Camera processing failed: {error}"
                )

    result = st.session_state.webcam_result

    if result is not None:

        st.divider()

        st.subheader("Camera Detection Result")

        st.image(
            result["image"],
            width="stretch",
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Objects Detected",
            len(result["detections"]),
        )

        c2.metric(
            "Inference Time",
            f"{result['elapsed'] * 1000:.1f} ms",
        )

        st.download_button(
            "⬇️ Download Camera Result",
            result["image"],
            "VisionTrack_Webcam_Result.png",
            "image/png",
            key="webcam_download",
        )

        if result["detections"]:

            st.subheader("Detection Details")

            st.dataframe(
                pd.DataFrame(result["detections"]),
                width="stretch",
                hide_index=True,
            )


# ============================================================
# 5. ANALYTICS
# ============================================================

elif page == "📊 Analytics":

    st.title("📊 Analytics Center")

    st.caption(
        "Analyze detection activity from the current session."
    )

    history = st.session_state.history

    if not history:

        st.info(
            "Process images or videos to generate analytics."
        )

    else:

        df = pd.DataFrame(history)

        total_objects = int(
            df["Objects Detected"].sum()
        )

        sessions = len(df)

        average = (
            total_objects / sessions
            if sessions else 0
        )

        a, b, c = st.columns(3)

        a.metric("Total Objects", total_objects)
        b.metric("Total Sessions", sessions)
        c.metric("Average Objects / Session", f"{average:.1f}")

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Objects by File")

            st.bar_chart(
                df.set_index("File")["Objects Detected"]
            )

        with right:

            st.subheader("Media Type Distribution")

            st.bar_chart(
                df["Type"].value_counts()
            )

        st.divider()

        st.subheader("Processing Time Analysis")

        st.line_chart(
            df.set_index("File")["Processing Time (seconds)"]
        )

        st.subheader("Complete Activity")

        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
        )


# ============================================================
# 6. REPORTS AND HISTORY
# ============================================================

elif page == "📁 Reports & History":

    st.title("📁 Reports & Processing History")

    history = st.session_state.history

    if not history:

        st.info(
            "No reports available. Process an image or video first."
        )

    else:

        df = pd.DataFrame(history)

        st.subheader("Processing History")

        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
        )

        st.divider()

        st.subheader("Export Reports")

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "⬇️ Export CSV",
                dataframe_csv(df),
                "VisionTrack_Report.csv",
                "text/csv",
                key="history_csv",
                use_container_width=True,
            )

        with col2:

            st.download_button(
                "⬇️ Export JSON",
                pd.Series(history).to_json(
                    orient="records",
                    indent=4,
                ).encode("utf-8"),
                "VisionTrack_Report.json",
                "application/json",
                key="history_json",
                use_container_width=True,
            )

        st.divider()

        a, b, c = st.columns(3)

        a.metric(
            "Total Objects",
            int(df["Objects Detected"].sum()),
        )

        b.metric(
            "Total Sessions",
            len(df),
        )

        c.metric(
            "Processing Time",
            f"{df['Processing Time (seconds)'].sum():.2f}s",
        )

        st.warning(
            "History is stored in the current Streamlit session. "
            "It is not a permanent database."
        )

        if st.button("🗑️ Clear Processing History"):

            st.session_state.history = []

            st.success("History cleared.")

            st.rerun()


# ============================================================
# 7. SETTINGS
# ============================================================

elif page == "⚙️ Settings":

    st.title("⚙️ System Settings")

    st.subheader("Current AI Configuration")

    settings = {
        "Application": "VisionTrack AI",
        "YOLO Model": model_label,
        "Model Path": str(model_path),
        "Detection Category": preset_label,
        "Confidence Threshold": conf,
        "IoU Threshold": iou,
        "Tracking Algorithm": tracker_label,
        "Tracker Configuration": str(TRACKERS[tracker_label]),
        "Object Labels": show_labels,
        "Confidence Display": show_conf,
        "Motion Trails": show_trails,
        "Virtual Counting Line": use_line,
        "Counting Line Position": line_pos,
    }

    st.json(settings)

    st.divider()

    st.subheader("Recommended Settings")

    st.markdown("""
    - **Faster processing:** Select a smaller YOLO model.
    - **Detection accuracy:** Adjust the confidence threshold.
    - **Object tracking:** Select ByteTrack or BoT-SORT.
    - **Video performance:** Reduce processing width.
    - **Motion visualization:** Enable motion trails.
    - **Object counting:** Enable the virtual counting line.
    """)

    st.divider()

    st.subheader("Technology Stack")

    st.write("Python | Streamlit | Ultralytics YOLO")
    st.write("OpenCV | NumPy | Pandas")
    st.write("ByteTrack | BoT-SORT")


# ============================================================
# 8. ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ About VisionTrack AI")

    st.markdown("""
    ### Project Overview

    VisionTrack AI is an intelligent computer vision platform
    designed to detect, track, count and analyze objects
    from images and videos.

    It combines deep learning and computer vision technologies
    to provide an interactive visual analytics workspace.

    ---

    ### Core Modules

    **1. Object Detection**

    Detects objects and identifies their classes using YOLO.

    **2. Multi-Object Tracking**

    Uses tracking algorithms to associate objects across frames.

    **3. Object Counting**

    Calculates unique object counts and optional line-crossing counts.

    **4. Visual Analytics**

    Displays object distribution, frame activity and tracking records.

    **5. Report Generation**

    Exports processing information as CSV and JSON.

    ---

    ### Technology Stack

    | Technology | Purpose |
    |---|---|
    | Python | Main programming language |
    | Streamlit | Web dashboard |
    | YOLO | Object detection |
    | OpenCV | Image and video processing |
    | ByteTrack | Object tracking |
    | BoT-SORT | Object tracking |
    | NumPy | Numerical processing |
    | Pandas | Data analysis |

    ---

    ### Real-World Applications

    - Traffic monitoring
    - Vehicle counting
    - Crowd analytics
    - Smart transportation
    - Industrial monitoring
    - Retail movement analysis

    ---

    ### Internship Project Details

    **Project Name:** VisionTrack AI

    **Domain:** Artificial Intelligence & Computer Vision

    **Project Type:** AI-Based Application Development

    **Interface:** Streamlit Web Application
    """)

    st.divider()

    st.success(
        "VisionTrack AI | Intelligent Vision Analytics Platform"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#879bbd;
    padding:15px;
    font-size:12px;
">
    🎯 <b>VisionTrack AI</b>
    <br>
    Intelligent Object Detection & Tracking Platform
    <br>
    Built with Python · YOLO · OpenCV · Streamlit
</div>
""", unsafe_allow_html=True)
