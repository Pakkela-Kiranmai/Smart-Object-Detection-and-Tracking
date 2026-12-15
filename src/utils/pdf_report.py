
from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image
)


def generate_detection_report(output, detected_image, original_image=None):
    """Generate a downloadable PDF detection report."""

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    elements = []

    # Report title
    elements.append(
        Paragraph("SMART OBJECT DETECTION REPORT", styles["Title"])
    )
    elements.append(Spacer(1, 12))

    # Date and time
    elements.append(
        Paragraph(
            f"<b>Generated:</b> {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"]
        )
    )
    elements.append(Spacer(1, 15))

    # Summary
    detections = output["detections"]

    average_confidence = (
        sum(item["confidence"] for item in detections) / len(detections)
        if detections else 0
    )

    elements.append(Paragraph("Detection Summary", styles["Heading2"]))

    summary_data = [
        ["Metric", "Result"],
        ["Total Objects", str(output["total_objects"])],
        ["Object Categories", str(len(output["object_counts"]))],
        ["Average Confidence", f"{average_confidence:.1%}"]
    ]

    summary_table = Table(summary_data, colWidths=[220, 220])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
    ]))

    elements.append(summary_table)
    elements.append(Spacer(1, 20))

    # Object-wise counts
    elements.append(Paragraph("Object-wise Count", styles["Heading2"]))

    count_data = [["Object", "Count"]]

    for name, count in output["object_counts"].items():
        count_data.append([name.title(), str(count)])

    count_table = Table(count_data, colWidths=[220, 220])
    count_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    elements.append(count_table)
    elements.append(Spacer(1, 20))

    # Detection details
    elements.append(Paragraph("Individual Detection Details", styles["Heading2"]))

    detail_data = [["Object", "Confidence"]]

    for item in detections:
        detail_data.append([
            item["object"].title(),
            f"{item['confidence']:.1%}"
        ])

    if len(detail_data) == 1:
        detail_data.append(["No objects detected", "-"])

    detail_table = Table(
        detail_data,
        colWidths=[220, 220],
        repeatRows=1
    )
    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6)
    ]))

    elements.append(detail_table)
    elements.append(Spacer(1, 20))

    # Detected image
    elements.append(Paragraph("Detected Image", styles["Heading2"]))

    image_buffer = BytesIO(detected_image)
    report_image = Image(image_buffer, width=450, height=280)
    report_image.hAlign = "CENTER"

    elements.append(report_image)

    # Original image (optional)
    if original_image:
        elements.append(Spacer(1, 15))
        elements.append(Paragraph("Original Image", styles["Heading2"]))

        original_buffer = BytesIO(original_image)
        original_report_image = Image(
            original_buffer,
            width=450,
            height=280
        )
        original_report_image.hAlign = "CENTER"
        elements.append(original_report_image)

    document.build(elements)

    buffer.seek(0)
    return buffer.getvalue()
