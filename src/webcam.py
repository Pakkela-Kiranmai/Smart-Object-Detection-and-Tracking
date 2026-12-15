
import cv2
import av
import time
import threading

from streamlit_webrtc import VideoProcessorBase
from src.detector import ObjectDetector


class WebcamSessionStats:
    """Store unique object tracking statistics."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.start_time = time.time()
            self.frame_count = 0
            self.seen_track_ids = set()
            self.object_counts = {}
            self.confidence_sum = 0.0
            self.tracked_count = 0

    def update(self, detections):

        with self.lock:

            self.frame_count += 1

            for detection in detections:

                track_id = detection["track_id"]
                object_name = detection["object"]

                # Count each tracked ID only once
                if track_id not in self.seen_track_ids:

                    self.seen_track_ids.add(track_id)

                    self.object_counts[object_name] = (
                        self.object_counts.get(object_name, 0) + 1
                    )

                    self.confidence_sum += detection["confidence"]
                    self.tracked_count += 1

    def get_summary(self):

        with self.lock:

            duration = time.time() - self.start_time

            average_confidence = (
                self.confidence_sum / self.tracked_count
                if self.tracked_count > 0
                else 0.0
            )

            return {
                "source": "webcam",
                "frame_count": self.frame_count,
                "total_objects": self.tracked_count,
                "object_counts": self.object_counts.copy(),
                "average_confidence": round(
                    average_confidence, 3
                ),
                "duration_seconds": round(duration, 2)
            }


class WebcamObjectDetector(VideoProcessorBase):

    def __init__(self, confidence=0.40, session_stats=None):

        self.detector = ObjectDetector()
        self.confidence = confidence

        self.last_frame_time = None
        self.fps = 0.0

        self.session_stats = (
            session_stats
            if session_stats is not None
            else WebcamSessionStats()
        )

        self.session_stats.reset()

    def recv(self, frame):

        # Convert video frame to OpenCV format
        image = frame.to_ndarray(format="bgr24")

        # Calculate FPS
        current_time = time.perf_counter()

        if self.last_frame_time is not None:

            elapsed = current_time - self.last_frame_time

            if elapsed > 0:

                current_fps = 1 / elapsed

                self.fps = (
                    0.8 * self.fps + 0.2 * current_fps
                    if self.fps > 0
                    else current_fps
                )

        self.last_frame_time = current_time

        # ==========================================
        # YOLO OBJECT TRACKING USING BYTETRACK
        # ==========================================

        results = self.detector.model.track(
            source=image,
            conf=self.confidence,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        result = results[0]

        detected_image = result.plot()

        tracked_detections = []
        current_counts = {}

        boxes = result.boxes

        if boxes is not None and boxes.id is not None:

            track_ids = boxes.id.int().cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()

            for track_id, class_id, score in zip(
                track_ids,
                class_ids,
                confidences
            ):

                object_name = result.names[class_id]

                tracked_detections.append({
                    "track_id": int(track_id),
                    "object": object_name,
                    "confidence": float(score)
                })

                current_counts[object_name] = (
                    current_counts.get(object_name, 0) + 1
                )

        # Update unique tracking statistics
        self.session_stats.update(tracked_detections)

        summary = self.session_stats.get_summary()

        # ==========================================
        # DISPLAY TRACKING INFORMATION
        # ==========================================

        panel_height = 105 + len(current_counts) * 30

        cv2.rectangle(
            detected_image,
            (10, 10),
            (340, panel_height),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            detected_image,
            f"Unique Objects: {summary['total_objects']}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            detected_image,
            f"FPS: {self.fps:.1f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            detected_image,
            f"Frames: {summary['frame_count']}",
            (20, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        y_position = 128

        for name, count in sorted(current_counts.items()):

            cv2.putText(
                detected_image,
                f"{name}: {count}",
                (20, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            y_position += 30

        return av.VideoFrame.from_ndarray(
            detected_image,
            format="bgr24"
        )
