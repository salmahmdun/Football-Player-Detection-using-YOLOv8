import random
from pathlib import Path
from ultralytics import YOLO
from config import BEST_MODEL, DATASET

model = YOLO(BEST_MODEL)

images = list((DATASET/"valid"/"images").glob("*.jpg"))

img = random.choice(images)

print(img)

results = model.predict(
    str(img),
    conf=0.15
)

for r in results:
    print("Detections:", len(r.boxes))