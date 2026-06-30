from ultralytics import YOLO
from config import DATA_YAML, TRAIN_OUTPUT

model = YOLO("yolov8s.pt")

model.train(
    data=str(DATA_YAML),
    epochs=25,
    imgsz=640,
    workers=8,
    project=str(TRAIN_OUTPUT),
    name="football_detector"
)