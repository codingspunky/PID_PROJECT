"""
Run the trained YOLOv8 model on a real P&ID diagram.

Two modes:
  - Simple: model.predict() on the full image (fine for smallish diagrams).
  - Tiled:  SAHI slices the image into overlapping tiles, predicts per tile,
            and merges results. Use this for large high-resolution diagrams
            where symbols are small relative to the page.

Run:
    python predict.py                    # simple mode
    python predict.py --tiled            # SAHI mode (requires `pip install sahi`)
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

# -------------------- Config --------------------
WEIGHTS = "runs/train/pid_symbols_v1/weights/best.pt"
SOURCE = "data/images/diagram1.png.png"
IMG_SIZE = 1024
CONF = 0.25
IOU = 0.45
PROJECT = "runs/predict"
RUN_NAME = "pid_diagram"
# Tiled-mode config
TILE_SIZE = 1024
TILE_OVERLAP = 0.2
# ------------------------------------------------


def run_simple():
    model = YOLO(WEIGHTS)
    results = model.predict(
        source=SOURCE,
        imgsz=IMG_SIZE,
        conf=CONF,
        iou=IOU,
        save=True,
        save_txt=True,
        save_conf=True,
        project=PROJECT,
        name=RUN_NAME,
        verbose=True,
    )
    total = sum(len(r.boxes) for r in results)
    print(f"\nDetected {total} symbols. Output saved under {PROJECT}/{RUN_NAME}/")


def run_tiled():
    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
    except ImportError:
        raise SystemExit("Install SAHI first: pip install sahi")

    det_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=WEIGHTS,
        confidence_threshold=CONF,
        image_size=IMG_SIZE,
    )

    result = get_sliced_prediction(
        SOURCE,
        det_model,
        slice_height=TILE_SIZE,
        slice_width=TILE_SIZE,
        overlap_height_ratio=TILE_OVERLAP,
        overlap_width_ratio=TILE_OVERLAP,
    )

    out_dir = Path(PROJECT) / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    result.export_visuals(export_dir=str(out_dir))
    print(f"\nDetected {len(result.object_prediction_list)} symbols.")
    print(f"Visualization saved under {out_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiled", action="store_true",
                        help="Use SAHI tiled inference for large diagrams")
    args = parser.parse_args()
    if args.tiled:
        run_tiled()
    else:
        run_simple()


if __name__ == "__main__":
    main()