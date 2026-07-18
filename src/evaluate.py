import random

from ultralytics import YOLO

from src.config import (
    BEST_MODEL,
    DATASET,
    PRED_OUTPUT,
)


def evaluate_random_images(
    sample_size: int = 5,
    confidence: float = 0.15,
):
    """
    Run predictions on random validation images
    for visual inspection.
    """

    model = YOLO(str(BEST_MODEL))

    image_paths = list(
        (DATASET / "valid" / "images").glob("*.jpg")
    )

    if not image_paths:
        raise FileNotFoundError(
            "No validation images found."
        )

    sample_size = min(
        sample_size,
        len(image_paths),
    )

    selected_images = random.sample(
        image_paths,
        sample_size,
    )

    print(
        f"Evaluating {sample_size} random images..."
    )

    for image_path in selected_images:

        print(
            f"\nImage: {image_path.name}"
        )

        results = model.predict(
            source=str(image_path),
            conf=confidence,
            save=True,
            project=str(PRED_OUTPUT),
            name="validation_samples",
            exist_ok=True,
        )

        for result in results:
            print(
                "Detections:",
                len(result.boxes),
            )


if __name__ == "__main__":
    evaluate_random_images()