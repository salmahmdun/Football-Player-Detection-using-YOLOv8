from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


# Dataset
DATASET = ROOT / "data" / "dataset"
DATA_YAML = DATASET / "data.yaml"


# Model
MODEL = "yolov8s.pt"
BEST_MODEL = ROOT / "models" / "best.pt"
LAST_MODEL = ROOT / "models" / "last.pt"


# Input videos
VIDEOS = ROOT / "data" / "videos"


# Outputs
OUTPUTS = ROOT / "outputs"

TRAIN_OUTPUT = OUTPUTS / "train"
PRED_OUTPUT = OUTPUTS / "predictions"
METRIC_OUTPUT = OUTPUTS / "metrics"