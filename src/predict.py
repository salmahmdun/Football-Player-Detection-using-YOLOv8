from pathlib import Path
import random

from ultralytics import YOLO

from src.config import (
    BEST_MODEL,
    DATASET,
    PRED_OUTPUT,
    VIDEOS,
)


def load_model():
    """
    Load the trained YOLOv8 model.
    """

    return YOLO(str(BEST_MODEL))


def predict_test_dataset(
    confidence: float = 0.15,
):
    """
    Run inference on the complete test dataset.
    """

    model = load_model()

    test_images = DATASET / "test" / "images"

    results = model.predict(
        source=str(test_images),
        conf=confidence,
        save=True,
        project=str(PRED_OUTPUT),
        name="test_predictions",
        exist_ok=True,
    )

    print(
        "Test predictions completed."
    )

    return results


def predict_random_validation_image(
    confidence: float = 0.15,
):
    """
    Run inference on one random validation image.
    """

    model = load_model()

    image_paths = list(
        (DATASET / "valid" / "images").glob("*.jpg")
    )

    if not image_paths:
        raise FileNotFoundError(
            "No validation images found."
        )

    image_path = random.choice(
        image_paths
    )

    print(
        f"Selected image: {image_path}"
    )

    results = model.predict(
        source=str(image_path),
        conf=confidence,
        save=True,
        project=str(PRED_OUTPUT),
        name="random_validation",
        exist_ok=True,
    )

    for result in results:
        print(
            "Total detections:",
            len(result.boxes),
        )

    return results


def predict_video(
    video_name: str,
    confidence: float = 0.15,
):
    """
    Run object detection on a video.
    """

    model = load_model()

    video_path = VIDEOS / video_name

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    results = model.predict(
        source=str(video_path),
        conf=confidence,
        show_labels=True,
        show_conf=True,
        save=True,
        line_width=2,
        project=str(PRED_OUTPUT),
        name="video_predictions",
        exist_ok=True,
    )

    print(
        "Video prediction completed."
    )

    return results


if __name__ == "__main__":

    # Test dataset inference
    # predict_test_dataset()

    # Random validation image
    # predict_random_validation_image()

    # Video inference
    predict_video(
        video_name=(
            "istockphoto-1426217303-640_adpp_is.mp4"
        ),
        confidence=0.15,
    )