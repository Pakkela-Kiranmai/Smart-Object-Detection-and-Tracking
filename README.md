# Smart Object Detection and Tracking System

An AI-powered computer vision application built using **YOLOv8, ByteTrack, OpenCV, and Streamlit** to detect, count, and track objects in images, webcam streams, and uploaded videos.

## Features

- **Image Detection:** Detect and classify objects using YOLOv8.
- **Live Webcam Detection:** Perform real-time object detection through a webcam.
- **Object Tracking:** Track objects across video frames using ByteTrack.
- **Video Tracking:** Upload videos and generate annotated output videos.
- **Object Counting:** Count detected objects by category.
- **Analytics Dashboard:** Visualize detection history and object statistics.
- **PDF Reports:** Generate downloadable detection reports.
- **Detection History:** Review previous detection sessions.

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- ByteTrack
- OpenCV
- Streamlit
- NumPy
- Pandas
- Plotly
- ReportLab

## Project Structure

```text
Smart_Object_Detection/
├── assets/
│   └── test_image.jpg
├── src/
│   ├── utils/
│   │   ├── analytics.py
│   │   ├── history.py
│   │   ├── image_utils.py
│   │   └── pdf_report.py
│   ├── detector.py
│   ├── video_tracker.py
│   └── webcam.py
├── tests/
│   └── test_detector.py
├── app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── yolov8n.pt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Pakkela-Kiranmai/Smart-Object-Detection-and-Tracking.git
cd Smart-Object-Detection-and-Tracking
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## Model

This project uses the **YOLOv8 Nano (`yolov8n.pt`)** pretrained model for efficient object detection and ByteTrack for object tracking across video frames.

## Deployment

The application can be deployed using **Streamlit Community Cloud**.

1. Sign in to Streamlit Community Cloud.
2. Connect your GitHub account.
3. Select the `Smart-Object-Detection-and-Tracking` repository.
4. Choose `main` as the branch.
5. Set the main file path to `app.py`.
6. Deploy the application.

Note: Live webcam functionality may be limited in cloud deployments. Uploaded video processing also depends on available cloud resources.

## Author

**Pakkela Kiranmai**

GitHub: https://github.com/Pakkela-Kiranmai