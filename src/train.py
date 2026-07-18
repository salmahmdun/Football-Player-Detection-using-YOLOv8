from ultralytics import YOLO

from src.config import (
    MODEL,
    DATA_YAML,
    TRAIN_OUTPUT,
)


def train_model():
    """
    Train YOLOv8 on the football detection dataset.
    """

    model = YOLO(MODEL)

    model.train(
        data=str(DATA_YAML),
        epochs=25,
        imgsz=640,
        workers=8,
        project=str(TRAIN_OUTPUT),
        name="football_detector",
    )


if __name__ == "__main__":
    train_model()