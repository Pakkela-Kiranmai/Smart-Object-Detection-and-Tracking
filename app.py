
import streamlit as st
import streamlit_webrtc as webrtc
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import tempfile
from pathlib import Path
from datetime import datetime

from PIL import Image

from src.detector import ObjectDetector
from src.video_tracker import VideoObjectTracker
from src.webcam import (
    WebcamObjectDetector,
    WebcamSessionStats
)

from src.utils.pdf_report import generate_detection_report

from src.utils.history import (
    save_detection_history,
    load_detection_history,
    save_webcam_session_history
)

from src.utils.analytics import (
    prepare_history_dataframe,
    get_object_distribution,
    get_analytics_summary,
    get_tracking_analytics
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Object Detection",
    page_icon="🎯",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main-title {
    font-size: 35px;
    font-weight: bold;
    color: #2563EB;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.markdown(
    '<p class="main-title">🎯 Smart Object Detection System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-powered object detection and tracking using YOLOv8, ByteTrack and OpenCV.</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_detector():
    return ObjectDetector()


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.40,
    step=0.05
)

st.sidebar.info(
    "Configure the confidence threshold for object detection."
)


# ==========================================
# APPLICATION TABS
# ==========================================

image_tab, video_tab, webcam_tab, history_tab = st.tabs([
    "🖼️ Image Detection",
    "🎞️ Video Tracking",
    "📷 Live Webcam",
    "📊 Detection History"
])


# ==========================================
# IMAGE DETECTION
# ==========================================

with image_tab:

    st.header("Image Object Detection")

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        original_image = np.array(image)

        st.subheader("Uploaded Image")

        st.image(
            original_image,
            caption="Original Image",
            use_container_width=True
        )

        if st.button(
            "🔍 Detect Objects",
            type="primary",
            key="image_detect"
        ):

            try:

                with st.spinner("Loading YOLO model..."):
                    detector = load_detector()

                with st.spinner("Detecting objects..."):

                    image_bgr = cv2.cvtColor(
                        original_image,
                        cv2.COLOR_RGB2BGR
                    )

                    output = detector.detect_objects(
                        image_bgr,
                        confidence
                    )

                save_detection_history(
                    output,
                    source="image"
                )

                st.success(
                    "Object detection completed successfully!"
                )

                detected_rgb = cv2.cvtColor(
                    output["annotated_image"],
                    cv2.COLOR_BGR2RGB
                )

                st.divider()

                # Image comparison

                st.subheader("Detection Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        original_image,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        detected_rgb,
                        caption="Detected Objects",
                        use_container_width=True
                    )

                st.divider()

                # Detection metrics

                st.subheader("Detection Summary")

                metric1, metric2, metric3 = st.columns(3)

                metric1.metric(
                    "Total Objects",
                    output["total_objects"]
                )

                metric2.metric(
                    "Object Categories",
                    len(output["object_counts"])
                )

                avg_confidence = (
                    np.mean([
                        item["confidence"]
                        for item in output["detections"]
                    ])
                    if output["detections"]
                    else 0.0
                )

                metric3.metric(
                    "Average Confidence",
                    f"{avg_confidence:.1%}"
                )

                # Object-wise counts

                st.subheader("Object-wise Count")

                if output["object_counts"]:

                    counts_df = pd.DataFrame(
                        list(output["object_counts"].items()),
                        columns=["Object", "Count"]
                    )

                    st.bar_chart(
                        counts_df.set_index("Object")
                    )

                    st.dataframe(
                        counts_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.warning("No objects detected.")

                # Detection details

                with st.expander("View Detection Details"):

                    st.dataframe(
                        output["detections"],
                        use_container_width=True
                    )

                # Download detected image

                image_bytes = cv2.imencode(
                    ".jpg",
                    output["annotated_image"]
                )[1].tobytes()

                st.download_button(
                    label="⬇️ Download Detected Image",
                    data=image_bytes,
                    file_name="detected_image.jpg",
                    mime="image/jpeg"
                )

                # Generate PDF report

                original_image_bytes = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(
                        original_image,
                        cv2.COLOR_RGB2BGR
                    )
                )[1].tobytes()

                pdf_bytes = generate_detection_report(
                    output=output,
                    detected_image=image_bytes,
                    original_image=original_image_bytes
                )

                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name="object_detection_report.pdf",
                    mime="application/pdf",
                    key="download_pdf_report"
                )

            except Exception as e:

                st.error("Image detection failed.")
                st.exception(e)




# ==========================================
# VIDEO UPLOAD AND OBJECT TRACKING
# ==========================================

with video_tab:

    st.header("Video Object Detection and Tracking")
    st.write(
        "Upload a video to detect objects frame by frame and track them "
        "using YOLOv8 and ByteTrack."
    )

    uploaded_video = st.file_uploader(
        "Upload a Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader"
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button(
            "🎯 Process Video and Track Objects",
            type="primary",
            key="process_uploaded_video"
        ):

            input_path = None
            output_path = None

            try:
                video_bytes = uploaded_video.getvalue()

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_video.name).suffix or ".mp4"
                ) as temp_video:
                    temp_video.write(video_bytes)
                    input_path = temp_video.name

                output_dir = Path("outputs")
                output_dir.mkdir(parents=True, exist_ok=True)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = output_dir / f"tracked_video_{timestamp}.mp4"

                tracker = VideoObjectTracker(confidence=confidence)

                with st.spinner(
                    "Processing video frames with YOLOv8 and ByteTrack. "
                    "Long videos may take some time..."
                ):
                    video_summary = tracker.process_video(
                        input_path=input_path,
                        output_path=output_path
                    )

                if not output_path.exists() or output_path.stat().st_size == 0:
                    raise RuntimeError("The processed video was not created.")

                st.success("Video tracking completed successfully!")

                st.subheader("Video Tracking Summary")

                metric1, metric2, metric3, metric4 = st.columns(4)

                metric1.metric(
                    "Unique Tracked Objects",
                    video_summary["total_objects"]
                )
                metric2.metric(
                    "Object Categories",
                    len(video_summary["object_counts"])
                )
                metric3.metric(
                    "Frames Processed",
                    video_summary["frame_count"]
                )
                metric4.metric(
                    "Average Confidence",
                    f'{video_summary["average_confidence"]:.1%}'
                )

                st.metric(
                    "Video Duration",
                    f'{video_summary["duration_seconds"]:.2f} seconds'
                )

                st.subheader("Tracked Objects by Category")

                if video_summary["object_counts"]:
                    video_counts_df = pd.DataFrame(
                        list(video_summary["object_counts"].items()),
                        columns=["Object", "Unique Count"]
                    )
                    st.bar_chart(video_counts_df.set_index("Object"))
                    st.dataframe(
                        video_counts_df,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "No objects received a ByteTrack ID in this video. "
                        "Try a lower confidence threshold or a clearer video."
                    )

                st.divider()
                st.subheader("Processed Video with Tracking IDs")

                output_video_bytes = output_path.read_bytes()
                st.video(output_video_bytes)

                st.download_button(
                    label="⬇️ Download Tracked Video",
                    data=output_video_bytes,
                    file_name=output_path.name,
                    mime="video/mp4",
                    key="download_tracked_video"
                )

                st.caption(
                    "Counts represent unique ByteTrack IDs observed during this "
                    "video. If an object disappears and is later assigned a new "
                    "ID, it may be counted again."
                )

            except Exception as e:
                st.error("Video tracking failed.")
                st.exception(e)

            finally:
                if input_path and Path(input_path).exists():
                    Path(input_path).unlink(missing_ok=True)

# ==========================================
# REAL-TIME WEBCAM DETECTION
# ==========================================

with webcam_tab:

    st.header("Real-Time Webcam Detection")

    st.write(
        "Detect, track and count objects through your webcam in real time."
    )

    st.warning(
        "Allow camera permission when requested by your browser."
    )

    # Persistent session statistics

    if "webcam_stats" not in st.session_state:

        st.session_state.webcam_stats = WebcamSessionStats()

    session_stats = st.session_state.webcam_stats

    # Start webcam

    ctx = webrtc.webrtc_streamer(
        key="smart-object-detection-webcam",
        mode=webrtc.WebRtcMode.SENDRECV,
        video_processor_factory=lambda: WebcamObjectDetector(
            confidence=confidence,
            session_stats=session_stats
        ),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.caption(
        "Click Start to activate your webcam and Stop to end detection."
    )

    # Display session statistics after webcam stops

    if not ctx.state.playing:

        summary = session_stats.get_summary()

        if summary["frame_count"] > 0:

            st.divider()

            st.subheader("Webcam Session Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Frames Processed",
                summary["frame_count"]
            )

            col2.metric(
                "Unique Tracked Objects",
                summary["total_objects"]
            )

            col3.metric(
                "Session Duration",
                f'{summary["duration_seconds"]:.1f} sec'
            )

            st.metric(
                "Average Tracking Confidence",
                f'{summary["average_confidence"]:.1%}'
            )

            st.subheader("Unique Tracked Objects by Category")

            if summary["object_counts"]:

                webcam_counts_df = pd.DataFrame(
                    list(summary["object_counts"].items()),
                    columns=["Object", "Count"]
                )

                st.bar_chart(
                    webcam_counts_df.set_index("Object")
                )

                st.dataframe(
                    webcam_counts_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No tracked objects were recorded during this session."
                )

            # Save webcam session

            if st.button(
                "💾 Save Webcam Session to History",
                type="primary",
                key="save_webcam_session"
            ):

                save_webcam_session_history(summary)

                st.success(
                    "Webcam session saved successfully!"
                )

                st.info(
                    "Open the Detection History tab to view your session."
                )


# ==========================================
# DETECTION HISTORY AND ANALYTICS DASHBOARD
# ==========================================

with history_tab:

    st.header("📊 Detection Analytics Dashboard")

    history = load_detection_history()

    if history:

        history_df = prepare_history_dataframe(history)

        # Normalize detection sources

        history_df["source"] = (
            history_df["source"]
            .fillna("unknown")
            .str.lower()
        )

        summary = get_analytics_summary(history_df)

        distribution_df = get_object_distribution(history_df)

        # ==========================================
        # 1. OVERALL STATISTICS
        # ==========================================

        st.subheader("Overall Statistics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            summary["total_records"]
        )

        col2.metric(
            "Total Objects",
            summary["total_objects"]
        )

        col3.metric(
            "Object Categories",
            summary["total_categories"]
        )

        col4.metric(
            "Most Detected",
            summary["most_detected_object"]
        )

        st.divider()

        # ==========================================
        # 2. OBJECT CATEGORY DISTRIBUTION
        # ==========================================

        st.subheader("Object Category Distribution")

        if not distribution_df.empty:

            pie_chart = px.pie(
                distribution_df,
                names="Object",
                values="Count",
                title="Distribution of Detected Objects",
                hole=0.4
            )

            st.plotly_chart(
                pie_chart,
                use_container_width=True
            )

            st.subheader("Object-wise Count")

            st.bar_chart(
                distribution_df.set_index("Object")
            )

        st.divider()

        # ==========================================
        # 3. DETECTION HISTORY TREND
        # ==========================================

        st.subheader("Detection History Trend")

        trend_df = history_df[
            ["timestamp", "total_objects"]
        ].dropna()

        if not trend_df.empty:

            trend_df = trend_df.set_index("timestamp")

            st.line_chart(
                trend_df,
                y="total_objects"
            )

        else:
            st.info("No detection trend data available.")

        st.divider()

        # ==========================================
        # 4. AVERAGE CONFIDENCE TREND
        # ==========================================

        st.subheader("Average Confidence Trend")

        confidence_df = history_df[
            ["timestamp", "average_confidence"]
        ].dropna()

        if not confidence_df.empty:

            confidence_df = confidence_df.set_index("timestamp")

            st.line_chart(
                confidence_df,
                y="average_confidence"
            )

        else:
            st.info("No confidence trend data available.")

        st.divider()

        # ==========================================
        # 5. IMAGE VS WEBCAM COMPARISON
        # ==========================================

        st.header("🔍 Image vs Webcam Comparison")

        image_records = history_df[
            history_df["source"] == "image"
        ]

        webcam_records = history_df[
            history_df["source"] == "webcam"
        ]

        image_objects = int(
            image_records["total_objects"].sum()
        )

        webcam_objects = int(
            webcam_records["total_objects"].sum()
        )

        source_col1, source_col2, source_col3, source_col4 = (
            st.columns(4)
        )

        source_col1.metric(
            "Image Sessions",
            len(image_records)
        )

        source_col2.metric(
            "Webcam Sessions",
            len(webcam_records)
        )

        source_col3.metric(
            "Image Objects",
            image_objects
        )

        source_col4.metric(
            "Saved Webcam Counts",
            webcam_objects
        )

        source_summary = pd.DataFrame({
            "Source": ["Image", "Webcam"],
            "Total Objects": [
                image_objects,
                webcam_objects
            ]
        })

        source_chart = px.bar(
            source_summary,
            x="Source",
            y="Total Objects",
            color="Source",
            text="Total Objects",
            title="Saved Object Counts by Source"
        )

        st.plotly_chart(
            source_chart,
            use_container_width=True
        )

        st.divider()

        # ==========================================
        # 6. CATEGORY-WISE SOURCE COMPARISON
        # ==========================================

        st.subheader("Category-wise Source Comparison")

        comparison_records = []

        for _, row in history_df.iterrows():

            for object_name, count in row["object_counts"].items():

                comparison_records.append({
                    "Source": row["source"].title(),
                    "Object": object_name.title(),
                    "Count": int(count)
                })

        if comparison_records:

            comparison_df = pd.DataFrame(
                comparison_records
            )

            grouped_comparison = (
                comparison_df.groupby(
                    ["Source", "Object"],
                    as_index=False
                )["Count"].sum()
            )

            category_chart = px.bar(
                grouped_comparison,
                x="Object",
                y="Count",
                color="Source",
                barmode="group",
                title="Object Categories by Detection Source"
            )

            st.plotly_chart(
                category_chart,
                use_container_width=True
            )

            st.dataframe(
                grouped_comparison,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No category comparison data available."
            )

        st.caption(
            "Image records contain per-image object counts. "
            "New ByteTrack webcam records contain unique track IDs. "
            "Older webcam records may use a different counting method."
        )

        st.divider()

        # ==========================================
        # 7. BYTETRACK OBJECT TRACKING ANALYTICS
        # ==========================================

        st.header("🎯 ByteTrack Object Tracking Analytics")

        tracking = get_tracking_analytics(history_df)

        if tracking["tracking_sessions"] > 0:

            st.subheader("Tracking Performance")

            track_col1, track_col2, track_col3, track_col4 = (
                st.columns(4)
            )

            track_col1.metric(
                "Tracking Sessions",
                tracking["tracking_sessions"]
            )

            track_col2.metric(
                "Unique Tracked Objects",
                tracking["unique_objects"]
            )

            track_col3.metric(
                "Frames Processed",
                tracking["total_frames"]
            )

            track_col4.metric(
                "Average Confidence",
                f'{tracking["average_confidence"]:.1%}'
            )

            st.metric(
                "Total Tracking Duration",
                f'{tracking["total_duration"]:.1f} seconds'
            )

            # Object distribution

            st.subheader("Tracked Object Distribution")

            tracking_distribution = tracking["object_distribution"]

            if not tracking_distribution.empty:

                tracking_chart = px.bar(
                    tracking_distribution,
                    x="Object",
                    y="Count",
                    color="Object",
                    text="Count",
                    title="Unique Tracked Objects by Category"
                )

                st.plotly_chart(
                    tracking_chart,
                    use_container_width=True
                )

                st.dataframe(
                    tracking_distribution,
                    use_container_width=True,
                    hide_index=True
                )

            # Session records

            st.subheader("ByteTrack Session Records")

            tracking_display = tracking["sessions"][
                [
                    "timestamp",
                    "total_objects",
                    "object_counts",
                    "average_confidence",
                    "frame_count",
                    "duration_seconds",
                    "tracking_mode"
                ]
            ].copy()

            tracking_display["timestamp"] = (
                tracking_display["timestamp"].astype(str)
            )

            tracking_display["average_confidence"] = (
                tracking_display["average_confidence"].map(
                    lambda value: f"{value:.1%}"
                )
            )

            tracking_display["object_counts"] = (
                tracking_display["object_counts"].apply(str)
            )

            st.dataframe(
                tracking_display,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No ByteTrack sessions saved yet. "
                "Start the webcam, allow object tracking, "
                "stop the session, and save it to history."
            )

        st.caption(
            "Unique tracked objects are counted using ByteTrack IDs. "
            "Track IDs may occasionally change if an object is lost "
            "and subsequently reacquired."
        )

        st.divider()

        # ==========================================
        # 8. PREVIOUS DETECTION RECORDS
        # ==========================================

        st.subheader("Previous Detection Records")

        display_df = history_df.copy()

        display_df["timestamp"] = (
            display_df["timestamp"].astype(str)
        )

        display_df["average_confidence"] = (
            display_df["average_confidence"].map(
                lambda value: f"{value:.1%}"
            )
        )

        display_df["object_counts"] = (
            display_df["object_counts"].apply(str)
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        # ==========================================
        # 9. DOWNLOAD ANALYTICS DATA
        # ==========================================

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Analytics Data",
            data=csv_data,
            file_name="detection_analytics.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No detection history available. "
            "Upload an image and perform detection first."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center>Smart Object Detection System | "
    "Powered by Python, YOLOv8, ByteTrack, OpenCV and Streamlit</center>",
    unsafe_allow_html=True
)
