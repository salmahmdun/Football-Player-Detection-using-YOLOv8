from ultralytics import YOLO
from config import BEST_MODEL, DATASET, PRED_OUTPUT

model = YOLO(BEST_MODEL)

model.predict(
    source=str(DATASET / "test" / "images"),
    conf=0.15,
    save=True,
    project=str(PRED_OUTPUT),
    name="test_predictions"
)