#!/usr/bin/env python3
"""
Evaluate a trained YOLO segmentation model on the TUDL (TUD-L) dataset.

Two evaluation tracks
---------------------
1. Val split (in-distribution)
   Uses the YOLO-format val split produced by bop_to_yolo.py.
   Covers all 3 TUDL classes.  Good for checking convergence.

2. BOP19 test set (out-of-distribution)
   Uses the raw BOP-format tudl_test_bop19 directory.
   All 3 TUDL objects appear in BOP19:
     dragon             (obj_id 1)
     frog               (obj_id 2)
     watering-can       (obj_id 3)
   Real camera images under 8 different lighting conditions.

Metrics reported (both tracks)
-------------------------------
  Box  : mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1
  Mask : mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1
  Per-class AP50 and AP50-95 for both box and mask
  Confusion matrix (saved as confusion_matrix.png)

Usage
-----
  # Evaluate best.pt on the val split only:
  python training/evaluate.py

  # Evaluate a specific checkpoint and also run BOP19 test:
  python training/evaluate.py \\
      --weights runs/segment/tudl_seg_v1/weights/best.pt \\
      --bop-test data/raw/extracted/test

  # Skip BOP19 test (val only):
  python training/evaluate.py --no-bop-test
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Config — must match bop_to_yolo.py
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.resolve()

# TUDL (TUD-L) BOP objects -- all 3 used for training and evaluation.
# Objects: dragon (1), frog (2), watering_can (3)
OBJ_NAMES: Dict[int, str] = {
    1: "dragon",
    2: "frog",
    3: "watering_can",
}
CLASS_MAP: Dict[int, int] = {
    obj_id: idx for idx, obj_id in enumerate(sorted(OBJ_NAMES))
}

DEFAULT_WEIGHTS = REPO_ROOT / "runs/segment/tudl_seg_v1/weights/best.pt"
DEFAULT_DATASET = REPO_ROOT / "data/yolo/dataset.yaml"
DEFAULT_BOP_TEST = REPO_ROOT / "data/raw/extracted/test"
DEFAULT_RESULTS = REPO_ROOT / "runs/eval"

MIN_VISIB_FRACT = 0.10
MIN_CONTOUR_AREA = 50
APPROX_EPS_FRAC = 0.003
NC = len(OBJ_NAMES)  # 3 classes


# ---------------------------------------------------------------------------
# BOP test-set → YOLO format (in a temp directory)
# ---------------------------------------------------------------------------

def _mask_to_polygon(mask, img_w: int, img_h: int) -> Optional[List[float]]:
    import cv2
    import numpy as np

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None
    perimeter = cv2.arcLength(largest, closed=True)
    approx = cv2.approxPolyDP(largest, APPROX_EPS_FRAC * perimeter, closed=True)
    if len(approx) < 3:
        return None
    pts = approx.reshape(-1, 2).astype(float)
    pts[:, 0] /= img_w
    pts[:, 1] /= img_h
    pts = __import__("numpy").clip(pts, 0.0, 1.0)
    return pts.flatten().tolist()


def convert_bop_test_to_yolo(bop_test_dir: Path, out_dir: Path) -> Optional[Path]:
    """
    Convert BOP-format test scenes to YOLO segmentation format.
    Only frames containing at least one target object are kept.
    Returns path to the generated dataset.yaml, or None if no frames found.
    """
    import cv2

    img_out = out_dir / "images" / "test"
    lbl_out = out_dir / "labels" / "test"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(p for p in bop_test_dir.iterdir() if p.is_dir())
    frames_written = 0
    instances_written = 0

    for scene_dir in scene_dirs:
        gt_path = scene_dir / "scene_gt.json"
        gt_info_path = scene_dir / "scene_gt_info.json"
        if not gt_path.exists():
            continue

        scene_gt: Dict = json.loads(gt_path.read_text())
        scene_gt_info: Dict = json.loads(gt_info_path.read_text()) if gt_info_path.exists() else {}

        for frame_key, annotations in scene_gt.items():
            frame_id = int(frame_key)
            gt_info_list = scene_gt_info.get(frame_key, [])

            # Check if frame has a visible target object
            has_target = any(
                ann["obj_id"] in OBJ_NAMES and (
                    gt_info_list[idx].get("visib_fract", 1.0) >= MIN_VISIB_FRACT
                    if idx < len(gt_info_list) else True
                )
                for idx, ann in enumerate(annotations)
            )
            if not has_target:
                continue

            # Locate RGB image
            img_src = None
            for ext in (".png", ".jpg"):
                p = scene_dir / "rgb" / f"{frame_id:06d}{ext}"
                if p.exists():
                    img_src = p
                    break
            if img_src is None:
                continue

            # Actual image dimensions (test images may differ from train)
            img = cv2.imread(str(img_src))
            if img is None:
                continue
            h, w = img.shape[:2]

            label_lines: List[str] = []
            for gt_idx, ann in enumerate(annotations):
                obj_id = ann["obj_id"]
                if obj_id not in OBJ_NAMES:
                    continue
                if gt_idx < len(gt_info_list):
                    if gt_info_list[gt_idx].get("visib_fract", 1.0) < MIN_VISIB_FRACT:
                        continue

                class_id = CLASS_MAP[obj_id]
                mask_path = scene_dir / "mask_visib" / f"{frame_id:06d}_{gt_idx:06d}.png"
                if not mask_path.exists():
                    continue

                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue

                polygon = _mask_to_polygon(mask, w, h)
                if polygon is None:
                    continue

                coords_str = " ".join(f"{v:.6f}" for v in polygon)
                label_lines.append(f"{class_id} {coords_str}")

            if not label_lines:
                continue

            stem = f"{scene_dir.name}_{frame_id:06d}"
            shutil.copy2(img_src, img_out / f"{stem}{img_src.suffix}")
            (lbl_out / f"{stem}.txt").write_text("\n".join(label_lines) + "\n")
            frames_written += 1
            instances_written += len(label_lines)

    if frames_written == 0:
        return None

    # Write dataset.yaml for the test split
    names_block = "\n".join(f"  {i}: {OBJ_NAMES[oid]}" for i, oid in enumerate(sorted(OBJ_NAMES)))
    yaml_content = (
        f"path: {out_dir.resolve()}\n"
        f"train: images/test\n"
        f"val:   images/test\n"
        f"test:  images/test\n"
        f"\n"
        f"nc: {len(OBJ_NAMES)}\n"
        f"names:\n{names_block}\n"
    )
    yaml_path = out_dir / "dataset_bop19.yaml"
    yaml_path.write_text(yaml_content)

    print(f"  BOP19 test converted: {frames_written} frames, {instances_written} instances")
    return yaml_path


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def print_results(results, track_name: str, class_names: List[str]) -> Dict:
    """Extract and print metrics from an Ultralytics Results object."""
    box = results.box
    seg = results.seg if hasattr(results, "seg") and results.seg is not None else None

    print(f"\n{'='*60}")
    print(f"  {track_name}")
    print(f"{'='*60}")
    print(f"  {'Metric':<30} {'Box':>10}  {'Mask':>10}")
    print(f"  {'-'*52}")

    metric_rows = [
        ("mAP @ 0.50",        box.map50,            seg.map50    if seg else "—"),
        ("mAP @ 0.50:0.95",   box.map,              seg.map      if seg else "—"),
        ("Precision",         box.mp,               seg.mp       if seg else "—"),
        ("Recall",            box.mr,               seg.mr       if seg else "—"),
    ]
    for name, bval, mval in metric_rows:
        bstr = f"{bval:.4f}" if isinstance(bval, float) else str(bval)
        mstr = f"{mval:.4f}" if isinstance(mval, float) else str(mval)
        print(f"  {name:<30} {bstr:>10}  {mstr:>10}")

    # F1 @ 0.5 (derived: 2*P*R / (P+R))
    def f1(p, r):
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    bf1 = f1(box.mp, box.mr)
    mf1 = f1(seg.mp, seg.mr) if seg else 0.0
    print(f"  {'F1 @ 0.50':<30} {bf1:>10.4f}  {mf1:>10.4f}")

    # Per-class breakdown
    print(f"\n  Per-class mAP@0.50")
    print(f"  {'Class':<22} {'Box AP50':>10}  {'Mask AP50':>10}  {'Box AP50-95':>12}  {'Mask AP50-95':>13}")
    print(f"  {'-'*72}")

    box_ap50     = box.ap50.tolist()   if hasattr(box, "ap50")  else []
    box_ap5095   = box.ap.tolist()     if hasattr(box, "ap")    else []
    seg_ap50     = seg.ap50.tolist()   if seg and hasattr(seg, "ap50") else []
    seg_ap5095   = seg.ap.tolist()     if seg and hasattr(seg, "ap")  else []

    summary_data = {}
    for i, cls_name in enumerate(class_names):
        b50    = box_ap50[i]   if i < len(box_ap50)   else float("nan")
        b5095  = box_ap5095[i] if i < len(box_ap5095) else float("nan")
        m50    = seg_ap50[i]   if i < len(seg_ap50)   else float("nan")
        m5095  = seg_ap5095[i] if i < len(seg_ap5095) else float("nan")
        print(
            f"  {cls_name:<22} {b50:>10.4f}  {m50:>10.4f}  {b5095:>12.4f}  {m5095:>13.4f}"
        )
        summary_data[cls_name] = {
            "box_ap50": b50, "box_ap5095": b5095,
            "mask_ap50": m50, "mask_ap5095": m5095,
        }

    return {
        "overall": {
            "box_map50": box.map50,
            "box_map5095": box.map,
            "box_precision": box.mp,
            "box_recall": box.mr,
            "box_f1": bf1,
            "mask_map50": seg.map50 if seg else None,
            "mask_map5095": seg.map  if seg else None,
            "mask_precision": seg.mp if seg else None,
            "mask_recall": seg.mr    if seg else None,
            "mask_f1": mf1,
        },
        "per_class": summary_data,
    }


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
        help=f"Path to model weights (.pt)  (default: {DEFAULT_WEIGHTS})",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Path to dataset.yaml for val-split evaluation  (default: {DEFAULT_DATASET})",
    )
    p.add_argument(
        "--bop-test",
        type=Path,
        default=DEFAULT_BOP_TEST,
        help=(
            "Path to BOP-format test directory (tudl_test_bop19 extracted). "
            f"(default: {DEFAULT_BOP_TEST})"
        ),
    )
    p.add_argument(
        "--no-bop-test",
        action="store_true",
        help="Skip the BOP19 out-of-distribution evaluation.",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"Directory to save evaluation artefacts  (default: {DEFAULT_RESULTS})",
    )
    p.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size  (default: 640)",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold  (default: 0.25)",
    )
    p.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold for NMS  (default: 0.5)",
    )
    p.add_argument(
        "--device",
        default="0",
        help='Device: "0", "cpu"  (default: "0")',
    )
    p.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size for inference  (default: 8)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not args.data.exists():
        raise FileNotFoundError(f"dataset.yaml not found: {args.data}")

    from ultralytics import YOLO

    args.results_dir.mkdir(parents=True, exist_ok=True)
    class_names = [OBJ_NAMES[oid] for oid in sorted(OBJ_NAMES)]

    print(f"Model   : {args.weights}")
    print(f"Classes : {class_names}")
    print(f"Device  : {args.device}")

    model = YOLO(str(args.weights))

    all_results = {}

    # ------------------------------------------------------------------
    # Track 1 — Val split (in-distribution, all 3 classes)
    # ------------------------------------------------------------------
    print("\n[Track 1] Val split -- in-distribution (dragon, frog, watering-can)")
    val_results = model.val(
        data=str(args.data),
        split="val",
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        batch=args.batch,
        plots=True,
        save_json=False,
        project=str(args.results_dir),
        name="val_split",
    )
    all_results["val_split"] = print_results(val_results, "Val Split (in-distribution, 3 classes)", class_names)

    # ------------------------------------------------------------------
    # Track 2 — BOP19 test (out-of-distribution)
    # ------------------------------------------------------------------
    if not args.no_bop_test:
        bop_dir = args.bop_test
        if not bop_dir.exists():
            print(f"\n[Track 2] BOP19 test dir not found: {bop_dir} — skipping")
        else:
            print("\n[Track 2] BOP19 test set -- out-of-distribution (real camera images)")
            print("  Objects: dragon (obj_id 1), frog (obj_id 2), watering-can (obj_id 3)")
            print("  Converting to YOLO format …")

            with tempfile.TemporaryDirectory(prefix="tudl_bop19_") as tmpdir:
                tmp_path = Path(tmpdir)
                yaml_path = convert_bop_test_to_yolo(bop_dir, tmp_path)

                if yaml_path is None:
                    print("  No target-object frames found in BOP19 test — skipping.")
                else:
                    bop_results = model.val(
                        data=str(yaml_path),
                        split="val",
                        imgsz=args.imgsz,
                        conf=args.conf,
                        iou=args.iou,
                        device=args.device,
                        batch=args.batch,
                        plots=True,
                        save_json=False,
                        project=str(args.results_dir),
                        name="bop19_test",
                    )
                    all_results["bop19_test"] = print_results(
                        bop_results,
                        "BOP19 Test (out-of-distribution, real images)",
                        class_names,
                    )

    # ------------------------------------------------------------------
    # Save JSON summary
    # ------------------------------------------------------------------
    out_json = args.results_dir / "eval_summary.json"
    with out_json.open("w") as f:
        json.dump(
            {
                "weights": str(args.weights),
                "conf": args.conf,
                "iou": args.iou,
                "results": all_results,
            },
            f,
            indent=2,
            default=lambda x: float(x) if hasattr(x, "__float__") else str(x),
        )

    print(f"\n{'='*60}")
    print(f"Evaluation complete.")
    print(f"  Summary JSON  : {out_json}")
    print(f"  Plots + CM    : {args.results_dir}/")
    print()
    print("Next step — export to ONNX:")
    print(f"  python training/export_onnx.py --weights {args.weights}")


if __name__ == "__main__":
    main()
