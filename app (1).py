
import os
import io
import time
import yaml
import torch
import pandas as pd
import streamlit as st
import plotly.express as px

from PIL import Image
from ultralytics import YOLO
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="wide"
)

# =====================================================
# 2. PATHS
# =====================================================

BASE = "/content/drive/MyDrive/AgriVision_AI_Dataset"

YOLO_PATH = os.path.join(
    BASE,
    "Trained_Models",
    "YOLOv8n_Final",
    "weights",
    "best.pt"
)

FASTER_PATH = os.path.join(
    BASE,
    "Trained_Models",
    "FasterRCNN_Custom.pth"
)

YAML_PATH = os.path.join(BASE, "data.yaml")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================
# 3. DARK THEME - FIXED
# =====================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #0B141B !important;
    color: #F1F5F9 !important;
}

/* TOP HEADER */
header[data-testid="stHeader"] {
    background-color: #0B141B !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #14232D !important;
}

[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

/* HEADINGS */
h1, h2, h3, h4 {
    color: #4ADE80 !important;
}

/* NORMAL TEXT */
p, label, li,
[data-testid="stMarkdownContainer"] {
    color: #E2E8F0;
}

/* FEATURE CARDS AND SUCCESS MESSAGES */
[data-testid="stAlert"],
[data-testid="stAlert"] > div {
    background-color: #1B302B !important;
    color: #F1F5F9 !important;
    border: 1px solid #28734B !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F1F5F9 !important;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background-color: #1D2B36 !important;
    border: 1px solid #28634A !important;
    padding: 18px !important;
    border-radius: 12px !important;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #4ADE80 !important;
}

/* BUTTONS */
.stButton > button,
.stDownloadButton > button {
    background-color: #166534 !important;
    color: #FFFFFF !important;
    border: 1px solid #22C55E !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #15803D !important;
    color: #FFFFFF !important;
    border: 1px solid #4ADE80 !important;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background-color: #1D2B36 !important;
    border: 1px solid #28634A !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

[data-testid="stFileUploader"] * {
    color: #F1F5F9 !important;
}

/* INPUTS AND SELECT BOXES */
.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div,
.stTextArea textarea {
    background-color: #1D2B36 !important;
    color: #FFFFFF !important;
    border-color: #3B6653 !important;
}

/* RADIO AND CHECKBOX */
.stRadio label,
.stCheckbox label {
    color: #F1F5F9 !important;
}

/* DATA TABLE */
[data-testid="stDataFrame"] {
    border: 1px solid #285C48 !important;
    border-radius: 10px !important;
}

/* DIVIDERS */
hr {
    border-color: #315344 !important;
}

/* CAPTIONS */
.stCaption {
    color: #94A3B8 !important;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. CLASS NAMES
# =====================================================

@st.cache_data
def load_names():
    with open(YAML_PATH, "r") as f:
        data = yaml.safe_load(f)

    names = data.get("names", [])

    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}

    return {i: str(v) for i, v in enumerate(names)}

try:
    CLASS_NAMES = load_names()
except Exception as e:
    st.error(f"Could not read data.yaml: {e}")
    st.stop()

# =====================================================
# 5. LOAD YOLO MODEL
# =====================================================

@st.cache_resource
def load_yolo():
    return YOLO(YOLO_PATH)

# =====================================================
# 6. LOAD FASTER R-CNN
# =====================================================

@st.cache_resource
def load_faster():
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=len(CLASS_NAMES) + 1
    )

    checkpoint = torch.load(
        FASTER_PATH,
        map_location="cpu",
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            state = checkpoint["model"]
        else:
            state = checkpoint
    else:
        state = checkpoint.state_dict()

    if isinstance(state, dict):
        state = {
            k.replace("module.", "", 1): v
            for k, v in state.items()
        }

    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    return model

# =====================================================
# 7. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "results" not in st.session_state:
    st.session_state.results = {}

if "reports" not in st.session_state:
    st.session_state.reports = []

# =====================================================
# 8. HEADER
# =====================================================

st.title("🌱 AgriVision AI")
st.markdown("### Smart Fruit Detection & Ripeness Analysis")
st.caption("Computer Vision Based Fruit Analysis System")

# =====================================================
# 9. SIDEBAR
# =====================================================

st.sidebar.title("🌿 AgriVision AI")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home Dashboard",
        "YOLOv8 Detection",
        "Faster R-CNN Detection",
        "Model Comparison",
        "Fruit Counting",
        "Ripeness Analysis",
        "Yield Estimation",
        "Batch Detection",
        "CSV Reports",
        "Prediction History",
        "Evaluation & Reports",
        "About Project"
    ]
)

confidence = st.sidebar.slider(
    "Detection Confidence",
    0.10,
    0.95,
    0.25,
    0.05
)

st.sidebar.divider()
st.sidebar.success("AI System Ready")
st.sidebar.write("Device:", str(DEVICE).upper())
st.sidebar.write("Fruit Classes:", len(CLASS_NAMES))

# =====================================================
# 10. MODEL STATUS
# =====================================================

if not os.path.exists(YOLO_PATH):
    st.error("YOLOv8 model file not found.")
    st.stop()

try:
    yolo_model = load_yolo()
except Exception as e:
    st.error(f"YOLO loading error: {e}")
    st.stop()

# =====================================================
# 11. YOLO DETECTION FUNCTION
# =====================================================

def run_yolo(image):

    start = time.time()

    result = yolo_model.predict(
        source=image,
        conf=confidence,
        verbose=False,
        device=str(DEVICE)
    )[0]

    elapsed = time.time() - start

    annotated = Image.fromarray(
        result.plot()[:, :, ::-1]
    )

    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        score = float(box.conf[0])

        name = CLASS_NAMES.get(
            class_id,
            str(class_id)
        )

        detections.append({
            "Fruit": name,
            "Confidence": round(score * 100, 2)
        })

    return annotated, detections, elapsed

# =====================================================
# 12. FASTER R-CNN DETECTION FUNCTION
# =====================================================

def run_faster(image):

    faster_model = load_faster()

    tensor = to_tensor(image).to(DEVICE)

    start = time.time()

    with torch.inference_mode():
        output = faster_model([tensor])[0]

    elapsed = time.time() - start

    boxes = output["boxes"].cpu()
    labels = output["labels"].cpu()
    scores = output["scores"].cpu()

    annotated = image.copy()
    from PIL import ImageDraw

    draw = ImageDraw.Draw(annotated)

    detections = []

    for box, label, score in zip(boxes, labels, scores):

        score = float(score)

        if score < confidence:
            continue

        class_id = int(label) - 1

        name = CLASS_NAMES.get(
            class_id,
            f"Class {class_id}"
        )

        x1, y1, x2, y2 = [float(v) for v in box]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="#00FF66",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            f"{name} {score:.2f}",
            fill="#00FF66"
        )

        detections.append({
            "Fruit": name,
            "Confidence": round(score * 100, 2)
        })

    return annotated, detections, elapsed

# =====================================================
# 13. COMMON RESULT FUNCTION
# =====================================================

def show_metrics(detections, elapsed):

    count = len(detections)

    average = (
        sum(x["Confidence"] for x in detections) / count
        if count else 0
    )

    a, b, c = st.columns(3)

    a.metric("Detected Fruits", count)
    b.metric("Average Confidence", f"{average:.2f}%")
    c.metric("Inference Time", f"{elapsed:.3f}s")

    if detections:

        df = pd.DataFrame(detections)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        return df

    st.warning("No fruits detected in this image.")
    return pd.DataFrame(columns=["Fruit", "Confidence"])

# =====================================================
# 14. SAVE HISTORY
# =====================================================

def save_history(filename, model_name, detections, elapsed):

    count = len(detections)

    avg = (
        sum(x["Confidence"] for x in detections) / count
        if count else 0
    )

    st.session_state.history.append({
        "Image": filename,
        "Model": model_name,
        "Detected Fruits": count,
        "Average Confidence": round(avg, 2),
        "Inference Time": round(elapsed, 3)
    })

    st.session_state.reports.append({
        "Image": filename,
        "Model": model_name,
        "Detections": detections,
        "Inference Time": round(elapsed, 3)
    })

# =====================================================
# 15. COMMON IMAGE UPLOADER
# =====================================================

def upload_image(key):

    file = st.file_uploader(
        "Upload Fruit Image",
        type=["jpg", "jpeg", "png"],
        key=key
    )

    if file is not None:
        return file, Image.open(file).convert("RGB")

    return None, None

# =====================================================
# 16. HOME DASHBOARD
# =====================================================

if page == "Home Dashboard":

    st.header("📊 Home Dashboard")

    total = len(st.session_state.history)

    yolo_count = sum(
        1 for x in st.session_state.history
        if x["Model"] == "YOLOv8"
    )

    faster_count = sum(
        1 for x in st.session_state.history
        if x["Model"] == "Faster R-CNN"
    )

    a, b, c, d = st.columns(4)

    a.metric("Total Analyses", total)
    b.metric("YOLOv8 Analyses", yolo_count)
    c.metric("Faster R-CNN Analyses", faster_count)
    d.metric("Fruit Classes", len(CLASS_NAMES))

    st.divider()

    st.subheader("Project Features")

    features = [
        "YOLOv8 Fruit Detection",
        "Faster R-CNN Detection",
        "Model Comparison",
        "Fruit Counting",
        "Ripeness Analysis",
        "Yield Estimation",
        "Batch Detection",
        "CSV Reports",
        "Prediction History",
        "Evaluation Reports"
    ]

    cols = st.columns(2)

    for i, feature in enumerate(features):
        cols[i % 2].success("✓ " + feature)

    st.info(
        "Upload a fruit image from the sidebar pages to start analysis."
    )

# =====================================================
# 17. YOLO DETECTION
# =====================================================

elif page == "YOLOv8 Detection":

    st.header("🍎 YOLOv8 Fruit Detection")

    file, image = upload_image("yolo_upload")

    if image is not None:

        st.image(image, caption="Original Image", width=500)

        if st.button("Run YOLOv8 Detection", type="primary"):

            with st.spinner("YOLOv8 analyzing image..."):

                try:
                    annotated, detections, elapsed = run_yolo(image)

                    st.session_state.results["YOLOv8"] = {
                        "image": annotated,
                        "detections": detections,
                        "time": elapsed,
                        "filename": file.name
                    }

                    save_history(
                        file.name,
                        "YOLOv8",
                        detections,
                        elapsed
                    )

                except Exception as e:
                    st.error(f"YOLO detection error: {e}")

        result = st.session_state.results.get("YOLOv8")

        if result:

            st.subheader("Detection Output")
            st.image(result["image"], width=650)

            df = show_metrics(
                result["detections"],
                result["time"]
            )

            if not df.empty:
                st.download_button(
                    "Download YOLO CSV",
                    df.to_csv(index=False),
                    "yolo_results.csv",
                    "text/csv"
                )

# =====================================================
# 18. FASTER R-CNN DETECTION
# =====================================================

elif page == "Faster R-CNN Detection":

    st.header("🔍 Faster R-CNN Fruit Detection")

    file, image = upload_image("faster_upload")

    if image is not None:

        st.image(image, caption="Original Image", width=500)

        if st.button("Run Faster R-CNN Detection", type="primary"):

            with st.spinner("Loading Faster R-CNN and analyzing..."):

                try:
                    annotated, detections, elapsed = run_faster(image)

                    st.session_state.results["Faster R-CNN"] = {
                        "image": annotated,
                        "detections": detections,
                        "time": elapsed,
                        "filename": file.name
                    }

                    save_history(
                        file.name,
                        "Faster R-CNN",
                        detections,
                        elapsed
                    )

                except Exception as e:
                    st.error(
                        "Faster R-CNN loading/inference failed. "
                        "Checkpoint architecture must match the saved model.\n\n"
                        + str(e)
                    )

        result = st.session_state.results.get("Faster R-CNN")

        if result:

            st.subheader("Detection Output")
            st.image(result["image"], width=650)

            df = show_metrics(
                result["detections"],
                result["time"]
            )

            if not df.empty:
                st.download_button(
                    "Download Faster R-CNN CSV",
                    df.to_csv(index=False),
                    "faster_rcnn_results.csv",
                    "text/csv"
                )

# =====================================================
# 19. MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.header("⚖️ YOLOv8 vs Faster R-CNN")

    file, image = upload_image("compare_upload")

    if image is not None:

        st.image(image, caption="Input Image", width=500)

        if st.button("Compare Both Models", type="primary"):

            comparison = {}

            try:

                with st.spinner("Running YOLOv8..."):
                    y_img, y_det, y_time = run_yolo(image)

                comparison["YOLOv8"] = {
                    "image": y_img,
                    "detections": y_det,
                    "time": y_time
                }

                with st.spinner("Running Faster R-CNN..."):
                    f_img, f_det, f_time = run_faster(image)

                comparison["Faster R-CNN"] = {
                    "image": f_img,
                    "detections": f_det,
                    "time": f_time
                }

                st.session_state.results["Comparison"] = comparison

                save_history(file.name, "YOLOv8", y_det, y_time)
                save_history(file.name, "Faster R-CNN", f_det, f_time)

            except Exception as e:
                st.error(f"Comparison error: {e}")

        comparison = st.session_state.results.get("Comparison")

        if comparison:

            y = comparison["YOLOv8"]
            f = comparison["Faster R-CNN"]

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("YOLOv8")
                st.image(y["image"], use_container_width=True)

            with col2:
                st.subheader("Faster R-CNN")
                st.image(f["image"], use_container_width=True)

            y_count = len(y["detections"])
            f_count = len(f["detections"])

            y_avg = (
                sum(x["Confidence"] for x in y["detections"]) / y_count
                if y_count else 0
            )

            f_avg = (
                sum(x["Confidence"] for x in f["detections"]) / f_count
                if f_count else 0
            )

            comparison_df = pd.DataFrame([
                {
                    "Model": "YOLOv8",
                    "Detection Count": y_count,
                    "Average Confidence": y_avg,
                    "Inference Time": y["time"]
                },
                {
                    "Model": "Faster R-CNN",
                    "Detection Count": f_count,
                    "Average Confidence": f_avg,
                    "Inference Time": f["time"]
                }
            ])

            st.subheader("Comparison Results")
            st.dataframe(comparison_df, use_container_width=True)

            # GRAPH 1: DETECTION COUNT
            st.subheader("Graph 1: Detection Count")

            st.plotly_chart(
                px.bar(
                    comparison_df,
                    x="Model",
                    y="Detection Count",
                    color="Model",
                    title="Detection Count Comparison"
                ),
                use_container_width=True
            )

            # GRAPH 2: CONFIDENCE
            st.subheader("Graph 2: Average Confidence")

            st.plotly_chart(
                px.bar(
                    comparison_df,
                    x="Model",
                    y="Average Confidence",
                    color="Model",
                    title="Average Confidence Comparison"
                ),
                use_container_width=True
            )

            # GRAPH 3: TIME
            st.subheader("Graph 3: Inference Time")

            st.plotly_chart(
                px.bar(
                    comparison_df,
                    x="Model",
                    y="Inference Time",
                    color="Model",
                    title="Inference Time Comparison"
                ),
                use_container_width=True
            )

            # GRAPH 4: FRUIT-WISE
            st.subheader("Graph 4: Fruit-wise Comparison")

            fruit_counts = []

            for model_name, model_result in comparison.items():

                counts = {}

                for item in model_result["detections"]:
                    name = item["Fruit"]
                    counts[name] = counts.get(name, 0) + 1

                for fruit, count in counts.items():
                    fruit_counts.append({
                        "Model": model_name,
                        "Fruit": fruit,
                        "Count": count
                    })

            if fruit_counts:

                fruit_df = pd.DataFrame(fruit_counts)

                st.plotly_chart(
                    px.bar(
                        fruit_df,
                        x="Fruit",
                        y="Count",
                        color="Model",
                        barmode="group",
                        title="Fruit-wise Detection Comparison"
                    ),
                    use_container_width=True
                )

            else:
                st.info("No fruits detected by either model.")

# =====================================================
# 20. FRUIT COUNTING
# =====================================================

elif page == "Fruit Counting":

    st.header("🍇 Fruit Counting")

    options = [
        key for key in ["YOLOv8", "Faster R-CNN"]
        if key in st.session_state.results
    ]

    if options:

        selected = st.selectbox("Select Detection Result", options)

        detections = st.session_state.results[selected]["detections"]

        if detections:

            df = pd.DataFrame(detections)

            counts = df["Fruit"].value_counts().reset_index()
            counts.columns = ["Fruit", "Count"]

            a, b = st.columns(2)

            a.metric("Total Fruits", len(detections))
            b.metric("Unique Fruit Classes", len(counts))

            st.plotly_chart(
                px.pie(
                    counts,
                    names="Fruit",
                    values="Count",
                    title="Fruit Count Distribution"
                ),
                use_container_width=True
            )

            st.dataframe(counts, use_container_width=True)

        else:
            st.warning("No fruits available to count.")

    else:
        st.info("Run a detection model first.")

# =====================================================
# 21. RIPENESS ANALYSIS
# =====================================================

elif page == "Ripeness Analysis":

    st.header("🍃 Fruit Ripeness Analysis")

    options = [
        key for key in ["YOLOv8", "Faster R-CNN"]
        if key in st.session_state.results
    ]

    if options:

        selected = st.selectbox("Select Model", options)

        detections = st.session_state.results[selected]["detections"]

        ripeness = {
            "Ripe": 0,
            "Unripe": 0,
            "Overripe": 0,
            "Rotten": 0,
            "Other": 0
        }

        for item in detections:

            name = item["Fruit"].lower()

            if "overripe" in name:
                ripeness["Overripe"] += 1
            elif "unripe" in name:
                ripeness["Unripe"] += 1
            elif "rotten" in name:
                ripeness["Rotten"] += 1
            elif "ripe" in name:
                ripeness["Ripe"] += 1
            else:
                ripeness["Other"] += 1

        ripeness_df = pd.DataFrame(
            list(ripeness.items()),
            columns=["Ripeness", "Count"]
        )

        st.plotly_chart(
            px.pie(
                ripeness_df,
                names="Ripeness",
                values="Count",
                title="Ripeness Distribution"
            ),
            use_container_width=True
        )

        st.dataframe(ripeness_df, use_container_width=True)

    else:
        st.info("Run a detection first to analyze ripeness.")

# =====================================================
# 22. YIELD ESTIMATION
# =====================================================

elif page == "Yield Estimation":

    st.header("⚖️ Approximate Yield Estimation")

    options = [
        key for key in ["YOLOv8", "Faster R-CNN"]
        if key in st.session_state.results
    ]

    if options:

        selected = st.selectbox("Select Model", options)

        detections = st.session_state.results[selected]["detections"]

        weights = {
            "Apple": 0.18,
            "Banana": 0.12,
            "Grape": 0.005,
            "Mango": 0.30,
            "Melon": 1.00,
            "Orange": 0.15,
            "Peach": 0.15,
            "Pear": 0.18
        }

        total_kg = 0

        for item in detections:

            fruit = item["Fruit"].split()[0]

            total_kg += weights.get(fruit, 0.15)

        st.metric(
            "Estimated Yield",
            f"{total_kg:.3f} kg"
        )

        st.info(
            "This is an approximate educational estimate based on assumed "
            "average fruit weights. It is not a real weighing system."
        )

        st.metric("Detected Fruit Count", len(detections))

    else:
        st.info("Run a detection first.")

# =====================================================
# 23. BATCH DETECTION
# =====================================================

elif page == "Batch Detection":

    st.header("📦 Batch Fruit Detection")

    files = st.file_uploader(
        "Upload multiple fruit images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    selected_model = st.selectbox(
        "Select Model",
        ["YOLOv8", "Faster R-CNN"]
    )

    if files and st.button("Start Batch Detection", type="primary"):

        batch_data = []

        progress = st.progress(0)

        for i, file in enumerate(files):

            image = Image.open(file).convert("RGB")

            try:

                if selected_model == "YOLOv8":
                    annotated, detections, elapsed = run_yolo(image)
                else:
                    annotated, detections, elapsed = run_faster(image)

                batch_data.append({
                    "Image": file.name,
                    "Model": selected_model,
                    "Detected Fruits": len(detections),
                    "Average Confidence": (
                        sum(x["Confidence"] for x in detections) /
                        len(detections)
                    ) if detections else 0,
                    "Inference Time": elapsed
                })

                save_history(
                    file.name,
                    selected_model,
                    detections,
                    elapsed
                )

                with st.expander(file.name):
                    st.image(annotated, use_container_width=True)
                    st.write(detections)

            except Exception as e:
                st.error(f"{file.name}: {e}")

            progress.progress((i + 1) / len(files))

        if batch_data:

            batch_df = pd.DataFrame(batch_data)

            st.success("Batch analysis completed!")

            st.dataframe(batch_df, use_container_width=True)

            st.download_button(
                "Download Batch CSV",
                batch_df.to_csv(index=False),
                "batch_report.csv",
                "text/csv"
            )

# =====================================================
# 24. CSV REPORTS
# =====================================================

elif page == "CSV Reports":

    st.header("📄 Downloadable CSV Reports")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download Complete CSV Report",
            df.to_csv(index=False),
            "agrivision_complete_report.csv",
            "text/csv"
        )

    else:
        st.info("No reports available yet.")

# =====================================================
# 25. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.header("📚 Prediction History")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []
            st.session_state.reports = []
            st.session_state.results = {}

            st.rerun()

    else:
        st.info("No prediction history available.")

# =====================================================
# 26. EVALUATION & REPORTS
# =====================================================

elif page == "Evaluation & Reports":

    st.header("📈 Evaluation & Reports")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        st.subheader("Model Usage Summary")

        st.dataframe(
            df.groupby("Model").agg(
                Total_Analyses=("Image", "count"),
                Total_Detections=("Detected Fruits", "sum"),
                Average_Confidence=("Average Confidence", "mean"),
                Average_Time=("Inference Time", "mean")
            ).reset_index(),
            use_container_width=True
        )

        st.subheader("Detection Count by Model")

        st.plotly_chart(
            px.bar(
                df,
                x="Model",
                y="Detected Fruits",
                color="Model",
                title="Detection Count"
            ),
            use_container_width=True
        )

        st.subheader("Inference Time by Model")

        st.plotly_chart(
            px.box(
                df,
                x="Model",
                y="Inference Time",
                color="Model",
                title="Inference Time Distribution"
            ),
            use_container_width=True
        )

        st.download_button(
            "Download Evaluation Data",
            df.to_csv(index=False),
            "evaluation_report.csv",
            "text/csv"
        )

        st.caption(
            "These are runtime and prediction summaries, not accuracy metrics. "
            "Ground-truth labels are required to calculate precision, recall and mAP."
        )

    else:
        st.info("Analyze images to generate evaluation reports.")

# =====================================================
# 27. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.header("🌱 About AgriVision AI")

    st.write("""
    AgriVision AI is a Computer Vision based fruit detection system.

    It uses two object detection models:

    1. YOLOv8
    2. Faster R-CNN

    The system detects fruits, counts them, analyzes ripeness,
    compares models and generates downloadable reports.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - YOLOv8
    - Faster R-CNN
    - PyTorch
    - OpenCV
    - Pandas
    - Plotly
    """)

    st.subheader("Supported Fruits")

    st.write(
        ", ".join(CLASS_NAMES.values())
    )

    st.success("AgriVision AI - Smart Fruit Detection System")

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AgriVision AI | Computer Vision Semester Project"
)
