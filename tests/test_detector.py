
import cv2
from src.detector import ObjectDetector


def main():

    print("=" * 50)
    print("SMART OBJECT DETECTION - MODEL TEST")
    print("=" * 50)

    # Load YOLO model
    detector = ObjectDetector()

    # Read test image
    image_path = "assets/test_image.jpg"
    image = cv2.imread(image_path)

    if image is None:
        print("Test image not found!")
        print("Place a JPG image at assets/test_image.jpg")
        return

    # Detect objects
    output = detector.detect_objects(image)

    print("\nDETECTION RESULTS")
    print("-" * 50)

    print("Total Objects:", output["total_objects"])

    print("\nObject Counts:")

    for name, count in output["object_counts"].items():
        print(f"{name}: {count}")

    # Save annotated image
    cv2.imwrite(
        "outputs/detected_image.jpg",
        output["annotated_image"]
    )

    print("\nDetection image saved successfully!")
    print("Location: outputs/detected_image.jpg")


if __name__ == "__main__":
    main()
