
import csv
import json
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HISTORY_FILE = PROJECT_ROOT / "outputs" / "detection_history.csv"

FIELDNAMES = [
    "timestamp",
    "source",
    "total_objects",
    "object_counts",
    "average_confidence",
    "frame_count",
    "duration_seconds",
    "tracking_mode"
]


def load_detection_history():
    """Load all saved detection records."""

    if not HISTORY_FILE.exists():
        return []

    with open(HISTORY_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader)


def _save_record(record):
    """Append a record while preserving existing history."""

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    existing_records = load_detection_history()

    normalized_records = []

    for old_record in existing_records:
        normalized_records.append({
            field: old_record.get(field, "")
            for field in FIELDNAMES
        })

    normalized_record = {
        field: record.get(field, "")
        for field in FIELDNAMES
    }

    normalized_records.append(normalized_record)

    with open(HISTORY_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(normalized_records)


def save_detection_history(output, source="image"):
    """Save image detection results."""

    detections = output["detections"]

    average_confidence = (
        sum(item["confidence"] for item in detections) / len(detections)
        if detections
        else 0.0
    )

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "total_objects": output["total_objects"],
        "object_counts": json.dumps(output["object_counts"]),
        "average_confidence": round(average_confidence, 3),
        "frame_count": "",
        "duration_seconds": "",
        "tracking_mode": "standard_detection"
    }

    _save_record(record)


def save_webcam_session_history(summary):
    """Save one completed webcam tracking session."""

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "webcam",
        "total_objects": summary["total_objects"],
        "object_counts": json.dumps(summary["object_counts"]),
        "average_confidence": summary["average_confidence"],
        "frame_count": summary["frame_count"],
        "duration_seconds": summary["duration_seconds"],
        "tracking_mode": "bytetrack_unique_ids"
    }

    _save_record(record)
