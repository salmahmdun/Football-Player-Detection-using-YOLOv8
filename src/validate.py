from ultralytics import YOLO
from config import BEST_MODEL, DATA_YAML

model = YOLO(BEST_MODEL)

metrics = model.val(
    data=str(DATA_YAML)
)

print(f"Precision: {metrics.box.mp*100:.2f}%")
print(f"Recall: {metrics.box.mr*100:.2f}%")
print(f"mAP50: {metrics.box.map50*100:.2f}%")
print(f"mAP50-95: {metrics.box.map*100:.2f}%")