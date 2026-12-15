# Smart Object Detection and Tracking System

An AI-powered computer vision application built using **YOLOv8, OpenCV, and Streamlit** to detect, count, and track objects in images, webcam streams, and uploaded videos.

## Features

- **Image Detection:** Detect and classify objects using YOLOv8.
- **Live Webcam Detection:** Detect objects through a live webcam stream.
- **Object Tracking:** Track objects across video frames using ByteTrack.
- **Video Tracking:** Upload videos and generate annotated output videos.
- **Object Counting:** Count detected objects by category.
- **Analytics Dashboard:** Visualize detection history and object statistics.
- **PDF Reports:** Generate downloadable detection reports.
- **Detection History:** Store and review previous detection sessions.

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
├── outputs/
├── src/
│   ├── utils/
│   ├── detector.py
│   ├── webcam.py
│   └── video_tracker.py
├── tests/
├── app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── yolov8n.pt
```

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
   cd YOUR_REPOSITORY
   ```

2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it on Windows:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## Model

This project uses the YOLOv8 Nano pretrained model (`yolov8n.pt`) for object detection.

## Deployment

The application can be deployed using Streamlit Community Cloud by connecting the GitHub repository and selecting `app.py` as the application entry point.

## Author

**Pakkela Kiranmai**

