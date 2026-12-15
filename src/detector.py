
from ultralytics import YOLO
import cv2
import numpy as np


class ObjectDetector:

    def __init__(self, model_path="yolov8n.pt"):
        """Initialize the YOLO object detection model."""

        print("Loading YOLO model...")

        self.model = YOLO(model_path)

        print("YOLO model loaded successfully!")

    def detect_objects(self, image, confidence=0.25):
        """Detect objects in an input image."""

        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("Invalid input image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        results = self.model.predict(
            source=image,
            conf=confidence,
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes
        annotated_image = result.plot()

        detections = []
        object_counts = {}

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                class_name = result.names[class_id]
                score = float(box.conf[0].item())

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                detections.append({
                    "object": class_name,
                    "confidence": round(score, 3),
                    "bounding_box": [x1, y1, x2, y2]
                })

                object_counts[class_name] = (
                    object_counts.get(class_name, 0) + 1
                )

        return {
            "annotated_image": annotated_image,
            "detections": detections,
            "object_counts": object_counts,
            "total_objects": len(detections)
        }
