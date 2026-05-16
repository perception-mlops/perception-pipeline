#!/usr/bin/env python3
"""
Train a YOLO segmentation model on the TUDL (TUD-L) real dataset.

Uses yolo11n-seg (nano) by default — appropriate for 3 classes with ~23 GB of
real training data.  Real images already cover domain variation, so moderate
augmentation is used.

Usage
-----
  # Default run:
  python training/train.py

  # Larger model if compute allows:
  python training/train.py --model yolo11s-seg.pt --epochs 150 --batch 32

  # Resume an interrupted run:
  python training/train.py --resume runs/segment/tudl_seg_v1/weights/last.pt
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.resolve()

DEFAULT_DATA   = REPO_ROOT / "data" / "yolo" / "dataset.yaml"
DEFAULT_MODEL  = "yolo11n-seg.pt"   # nano — 3 classes, real data, fast convergence
DEFAULT_EPOCHS = 150
DEFAULT_IMGSZ  = 640
DEFAULT_BATCH  = 64                 # conservative default; increase on high-VRAM GPU
DEFAULT_DEVICE = "0"                # GPU 0; use "cpu" if no CUDA
DEFAULT_NAME   = "tudl_seg_v1"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Path to dataset.yaml  (default: {DEFAULT_DATA})",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Model weights to start from. "
            "Use a .pt name to download pretrained weights, "
            "or a full path to resume from a checkpoint. "
            f"(default: {DEFAULT_MODEL})"
        ),
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs  (default: {DEFAULT_EPOCHS})",
    )
    p.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Input image size (square)  (default: {DEFAULT_IMGSZ})",
    )
    p.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Batch size  (default: {DEFAULT_BATCH})",
    )
    p.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help='Device to train on: "0", "0,1", "cpu"  (default: "0")',
    )
    p.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help=f"Run name under runs/segment/  (default: {DEFAULT_NAME})",
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to last.pt to resume an interrupted training run.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of dataloader workers  (default: 4)",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early-stop patience (epochs without improvement)  (default: 20)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"dataset.yaml not found at {args.data}\n"
            "Run training/bop_to_yolo.py first."
        )

    # Resume from checkpoint or start fresh
    if args.resume:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        print(f"Resuming from {args.resume}")
        model = YOLO(str(args.resume))
        results = model.train(resume=True)
    else:
        print(f"Starting new run: {args.model}  -->  runs/segment/{args.name}")
        model = YOLO(args.model)
        results = model.train(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            name=args.name,
            project="runs/segment",
            workers=args.workers,
            patience=args.patience,
            # Augmentation for real training data.
            # Domain shift is smaller than sim-to-real, so less aggressive.
            hsv_h=0.015,        # hue shift
            hsv_s=0.4,          # saturation
            hsv_v=0.3,          # brightness
            flipud=0.1,
            fliplr=0.5,
            mosaic=0.5,         # moderate mosaic (real images, less clutter needed)
            mixup=0.05,
            copy_paste=0.1,     # effective for segmentation
            # Logging
            save=True,
            save_period=10,
            plots=True,
            val=True,
        )

    # Best weights path
    best = Path("runs") / "segment" / args.name / "weights" / "best.pt"
    print(f"\nTraining complete.")
    print(f"  Best weights : {best}")
    print(f"\nNext step -- export to ONNX:")
    print(f"  python training/export_onnx.py --weights {best}")


if __name__ == "__main__":
    main()
