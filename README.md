# Real Time Object Detection using Yolov8

## Project Overview

This project implements a real-time object detection web application using Ultralytics YOLOv8 and Streamlit. The application allows users to capture images through a webcam and perform object detection with adjustable confidence and IoU thresholds to improve detection accuracy and reduce false positives.

The system is designed to provide an interactive and user-friendly interface while maintaining high detection performance.

## Features

- Real-time object detection using YOLOv8
- Adjustable Confidence Threshold to control false positives
- IoU Threshold tuning for Non-Maximum Suppression
- Detection summary with confidence scores
- Object count display
- Webcam-based image capture
- Optimized model loading using Streamlit caching

## Tech Stack

- Python
- Streamlit
- Ultralytics YOLOv8
- OpenCV
- NumPy
- Pandas

## How It Works

1. The user captures an image using the webcam.
2. The image is converted to OpenCV format.
3. The YOLOv8 model processes the image and detects objects.
4. Non-Maximum Suppression removes overlapping bounding boxes.
5. The application displays:
   - Annotated image with bounding boxes
   - Confidence scores
   - Detected object summary

## Model Details

The application uses pretrained YOLOv8 models trained on the COCO dataset,capable of detecting 80 object classes.

Available model options:
- yolov8n (Fast and lightweight)
- yolov8m (Balanced performance)
- yolov8l (Higher accuracy)

Confidence and IoU thresholds can be adjusted to optimize detection performance.

## Installation (Run Locally)

Clone the repository:

1. Create a virtual environment: python -m venv venv
2. Activate the environment: Windows: venv\Scripts\activate
3. Install dependencies: pip install -r requirements.txt
4. Run the application: streamlit run app.py

## Deployment

The application can be deployed using Streamlit-compatible platforms such as Hugging Face Spaces.
This project is deployed on Hugging Face Spaces using the Streamlit SDK with Python 3.10 runtime.

## Performance Optimization
- Used @st.cache_resource to prevent model reloading
- Adjustable confidence threshold to reduce false positives
- IoU-based Non-Maximum Suppression tuning
- Option to use different YOLOv8 model variants (n, m, l)

## Applications

- Smart surveillance systems
- Traffic monitoring
- Retail analytics
- Autonomous systems
- Safety monitoring

## Conclusion

This project demonstrates efficient real-time object detection using deep learning and computer vision techniques. It showcases the practical implementation of YOLOv8 for fast and accurate object recognition in live video streams.

## Author
Boddu Chaitanya



