#!/usr/bin/env python3
"""
Export a trained YOLO segmentation model to ONNX for C++ inference via ONNX Runtime.

The exported model is validated with onnxruntime to ensure it runs correctly
before being placed in the models/ directory for deployment.

Usage
-----
  # Export best.pt from the TUDL run:
  python training/export_onnx.py

  # Export a specific checkpoint:
  python training/export_onnx.py --weights path/to/best.pt

  # Export with dynamic batch size (needed for variable-batch C++ inference):
  python training/export_onnx.py --dynamic

  # Export with INT8 quantisation (smaller, faster on CPU/edge):
  python training/export_onnx.py --int8
"""

import argparse
import shutil
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_WEIGHTS = REPO_ROOT / "runs/segment/tudl_seg_v1/weights/best.pt"
DEFAULT_OUT_DIR = REPO_ROOT / "models"
DEFAULT_IMGSZ = 640


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to .pt weights file  (default: {DEFAULT_WEIGHTS})",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for the .onnx file  (default: {DEFAULT_OUT_DIR})",
    )
    p.add_argument(
        "--name",
        default="yolo_detector.onnx",
        help="Output filename  (default: yolo_detector.onnx)",
    )
    p.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Input image size  (default: {DEFAULT_IMGSZ})",
    )
    p.add_argument(
        "--dynamic",
        action="store_true",
        help="Export with dynamic batch axis (required for variable-batch C++ inference).",
    )
    p.add_argument(
        "--int8",
        action="store_true",
        help="Apply INT8 quantisation after export (smaller model, faster on CPU/Jetson).",
    )
    p.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version  (default: 12, minimum for ONNX Runtime on Jetson).",
    )
    p.add_argument(
        "--simplify",
        action="store_true",
        default=True,
        help="Run onnx-simplifier to remove redundant nodes  (default: True).",
    )
    p.add_argument(
        "--no-simplify",
        dest="simplify",
        action="store_false",
        help="Skip onnx-simplifier.",
    )
    p.add_argument(
        "--device",
        default="0",
        help='Device for export: "0" (GPU) or "cpu"  (default: "0")',
    )
    p.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip ONNX Runtime validation after export.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_onnx(onnx_path: Path, imgsz: int) -> None:
    """Run a dummy forward pass through the ONNX model with onnxruntime."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("  [warn] onnxruntime not installed — skipping validation.")
        print("         Install with: pip install onnxruntime")
        return

    print(f"\nValidating with ONNX Runtime …")
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3  # suppress INFO logs

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        sess = ort.InferenceSession(str(onnx_path), sess_opts=sess_opts, providers=providers)
    except Exception:
        sess = ort.InferenceSession(str(onnx_path), sess_opts=sess_opts, providers=["CPUExecutionProvider"])

    inp = sess.get_inputs()[0]
    print(f"  Input  : {inp.name}  shape={inp.shape}  dtype={inp.type}")
    for out in sess.get_outputs():
        print(f"  Output : {out.name}  shape={out.shape}  dtype={out.type}")

    # Dummy inference — batch of 1 image, CHW float32 in [0,1]
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    t0 = time.perf_counter()
    outputs = sess.run(None, {inp.name: dummy})
    elapsed = (time.perf_counter() - t0) * 1000

    print(f"  Dummy inference: {elapsed:.1f} ms")
    for i, out in enumerate(outputs):
        print(f"  output[{i}] shape: {out.shape}  dtype: {out.dtype}")

    print("  ONNX Runtime validation passed.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(
            f"Weights not found: {args.weights}\n"
            "Run training/train.py first, or pass --weights <path>."
        )

    from ultralytics import YOLO

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("YOLO → ONNX Export")
    print("=" * 60)
    print(f"  Weights   : {args.weights}")
    print(f"  Output    : {args.out_dir / args.name}")
    print(f"  imgsz     : {args.imgsz}")
    print(f"  opset     : {args.opset}")
    print(f"  dynamic   : {args.dynamic}")
    print(f"  simplify  : {args.simplify}")
    print(f"  int8      : {args.int8}")
    print()

    model = YOLO(str(args.weights))

    # Ultralytics exports to <weights_stem>.onnx in the same directory as the .pt
    print("Exporting …")
    exported_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=args.simplify,
        int8=args.int8,
        device=args.device,
    )

    # Move to models/ with the chosen name
    exported_path = Path(exported_path)
    dest = args.out_dir / args.name
    shutil.move(str(exported_path), str(dest))
    print(f"\nExported → {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")

    # Validate
    if not args.skip_validate:
        validate_onnx(dest, args.imgsz)

    print()
    print("=" * 60)
    print("Export complete.")
    print(f"  Model path : {dest}")
    print()
    print("Model metadata:")
    print(f"  Classes    : dragon, frog, watering_can")
    print(f"  Input      : 1 × 3 × {args.imgsz} × {args.imgsz}  float32  [0, 1]")
    print(f"  Task       : segmentation (boxes + masks)")
    print()
    print("Deployment:")
    print(f"  Copy {dest} to the perception_ws and update the")
    print(f"  yolo_detector ROS 2 node config to point to it.")


if __name__ == "__main__":
    main()
