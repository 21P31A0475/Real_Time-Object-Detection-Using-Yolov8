import streamlit as st
import numpy as np
import cv2
from ultralytics import YOLO
from PIL import Image
import pandas as pd

st.set_page_config(page_title="YOLOv8 Object Detection", layout="wide")

st.title("Real Time Object Detection using YOLOv8")

model_option = st.selectbox(
    "Select YOLO Model",
    ["yolov8n.pt", "yolov8m.pt", "yolov8l.pt"]
)

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

model = load_model(model_option)

col1, col2 = st.columns(2)

with col1:
    confidence = st.slider(
        "Confidence Threshold",
        0.1, 1.0, 0.6, 0.05
    )

with col2:
    iou_threshold = st.slider(
        "IoU Threshold (NMS Control)",
        0.1, 1.0, 0.5, 0.05
    )

camera_image = st.camera_input("Capture Image from Webcam")

if camera_image is not None:

    image = Image.open(camera_image)
    image_np = np.array(image)
    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    results = model(image_np, conf=confidence, iou=iou_threshold)

    annotated_frame = results[0].plot()
    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

    st.image(annotated_frame, caption="Detected Output", use_column_width=True)

    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:

        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        class_names = results[0].names

        detected_labels = [class_names[i] for i in class_ids]

        detection_data = pd.DataFrame({
            "Object": detected_labels,
            "Confidence": [round(float(c)*100, 2) for c in confidences]
        })

        st.subheader("Detection Summary")
        st.dataframe(detection_data)

        object_counts = detection_data["Object"].value_counts()

        st.subheader("Object Count")
        st.write(object_counts)

        st.success(f"Total Objects Detected: {len(detected_labels)}")

    else:
        st.warning("No objects detected. Try lowering confidence threshold.")