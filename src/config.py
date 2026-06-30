from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "data" / "dataset"
DATA_YAML = DATASET / "data.yaml"

MODEL = "yolov8s.pt"

OUTPUTS = ROOT / "outputs"
TRAIN_OUTPUT = OUTPUTS / "train"
PRED_OUTPUT = OUTPUTS / "predictions"
METRIC_OUTPUT = OUTPUTS / "metrics"

BEST_MODEL = ROOT / "models" / "best.pt"