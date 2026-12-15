
import cv2
from pathlib import Path

from src.detector import ObjectDetector


class VideoObjectTracker:
    """Detect and track unique objects in uploaded videos using YOLO and ByteTrack."""

    def __init__(self, confidence=0.40):
        self.detector = ObjectDetector()
        self.confidence = confidence

    def process_video(self, input_path, output_path):
        input_path = str(input_path)
        output_path = str(output_path)

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            raise ValueError("Unable to open the uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Invalid video dimensions.")

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise ValueError("Unable to create the output video.")

        seen_track_ids = set()
        object_counts = {}
        confidence_sum = 0.0
        tracked_objects = 0
        processed_frames = 0

        try:
            while True:
                success, frame = cap.read()

                if not success:
                    break

                results = self.detector.model.track(
                    source=frame,
                    conf=self.confidence,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False
                )

                result = results[0]
                annotated_frame = result.plot()

                if result.boxes is not None:
                    boxes = result.boxes

                    if boxes.id is not None:
                        track_ids = boxes.id.int().cpu().tolist()
                        class_ids = boxes.cls.int().cpu().tolist()
                        confidences = boxes.conf.cpu().tolist()

                        for track_id, class_id, confidence in zip(
                            track_ids,
                            class_ids,
                            confidences
                        ):
                            if track_id in seen_track_ids:
                                continue

                            seen_track_ids.add(track_id)

                            object_name = result.names[int(class_id)]

                            object_counts[object_name] = (
                                object_counts.get(object_name, 0) + 1
                            )

                            confidence_sum += float(confidence)
                            tracked_objects += 1

                processed_frames += 1
                writer.write(annotated_frame)

        finally:
            cap.release()
            writer.release()

        average_confidence = (
            confidence_sum / tracked_objects
            if tracked_objects
            else 0.0
        )

        return {
            "output_path": output_path,
            "total_objects": tracked_objects,
            "object_counts": object_counts,
            "average_confidence": round(average_confidence, 3),
            "frame_count": processed_frames,
            "video_fps": round(fps, 2),
            "duration_seconds": round(processed_frames / fps, 2),
            "tracking_mode": "bytetrack_unique_ids"
        }
