
import json
import pandas as pd


def prepare_history_dataframe(history):
    """Convert detection history into a structured DataFrame."""

    if not history:
        return pd.DataFrame()

    df = pd.DataFrame(history)

    # Support older CSV records without tracking_mode.
    if "tracking_mode" not in df.columns:
        df["tracking_mode"] = ""

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df["total_objects"] = pd.to_numeric(
        df["total_objects"],
        errors="coerce"
    ).fillna(0)

    df["average_confidence"] = pd.to_numeric(
        df["average_confidence"],
        errors="coerce"
    ).fillna(0)

    df["frame_count"] = pd.to_numeric(
        df.get("frame_count", pd.Series(index=df.index, dtype=float)),
        errors="coerce"
    ).fillna(0)

    df["duration_seconds"] = pd.to_numeric(
        df.get("duration_seconds", pd.Series(index=df.index, dtype=float)),
        errors="coerce"
    ).fillna(0)

    def parse_counts(value):
        if isinstance(value, dict):
            return value

        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return {}

    df["object_counts"] = df["object_counts"].apply(parse_counts)

    return df.sort_values("timestamp")


def get_object_distribution(df):
    """Calculate total count for each detected object category."""

    distribution = {}

    if df.empty:
        return pd.DataFrame(columns=["Object", "Count"])

    for counts in df["object_counts"]:
        for object_name, count in counts.items():
            distribution[object_name] = (
                distribution.get(object_name, 0) + int(count)
            )

    return pd.DataFrame(
        [
            {"Object": name.title(), "Count": count}
            for name, count in distribution.items()
        ]
    ).sort_values("Count", ascending=False)


def get_analytics_summary(df):
    """Calculate dashboard summary metrics."""

    if df.empty:
        return {
            "total_records": 0,
            "total_objects": 0,
            "total_categories": 0,
            "most_detected_object": "N/A",
            "average_confidence": 0
        }

    distribution = get_object_distribution(df)

    most_detected = (
        distribution.iloc[0]["Object"]
        if not distribution.empty
        else "N/A"
    )

    return {
        "total_records": len(df),
        "total_objects": int(df["total_objects"].sum()),
        "total_categories": len(distribution),
        "most_detected_object": most_detected,
        "average_confidence": df["average_confidence"].mean()
    }


def get_tracking_analytics(df):
    """Calculate analytics for saved ByteTrack webcam sessions."""

    if df.empty or "tracking_mode" not in df.columns:
        tracking_df = pd.DataFrame()
    else:
        tracking_df = df[
            df["tracking_mode"] == "bytetrack_unique_ids"
        ].copy()

    if tracking_df.empty:
        return {
            "tracking_sessions": 0,
            "unique_objects": 0,
            "average_confidence": 0,
            "total_frames": 0,
            "total_duration": 0,
            "object_distribution": pd.DataFrame(
                columns=["Object", "Count"]
            ),
            "sessions": tracking_df
        }

    distribution = get_object_distribution(tracking_df)

    return {
        "tracking_sessions": len(tracking_df),
        "unique_objects": int(tracking_df["total_objects"].sum()),
        "average_confidence": tracking_df["average_confidence"].mean(),
        "total_frames": int(tracking_df["frame_count"].sum()),
        "total_duration": tracking_df["duration_seconds"].sum(),
        "object_distribution": distribution,
        "sessions": tracking_df
    }
