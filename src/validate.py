from ultralytics import YOLO

from src.config import (
    BEST_MODEL,
    DATA_YAML,
    METRIC_OUTPUT,
)


def validate_model():
    """
    Evaluate the trained YOLOv8 model on the validation dataset.
    """

    model = YOLO(str(BEST_MODEL))

    metrics = model.val(
        data=str(DATA_YAML),
        project=str(METRIC_OUTPUT),
        name="validation",
        exist_ok=True,
    )

    print("\nValidation Results")
    print("-" * 30)

    print(
        f"Precision: "
        f"{metrics.box.mp * 100:.2f}%"
    )

    print(
        f"Recall: "
        f"{metrics.box.mr * 100:.2f}%"
    )

    print(
        f"mAP50: "
        f"{metrics.box.map50 * 100:.2f}%"
    )

    print(
        f"mAP50-95: "
        f"{metrics.box.map * 100:.2f}%"
    )

    return metrics


if __name__ == "__main__":
    validate_model()