#!/usr/bin/env python3
"""
Convert the TUDL BOP-format train_real dataset to YOLO segmentation format.

Input  (BOP format, produced by download_and_filter.py)
-------
  <train-dir>/
    <scene_id>/
      rgb/              *.png images
      mask_visib/       <frame_id>_<gt_idx>.png  (binary, 0/255)
      scene_gt.json     obj_id + pose per annotation
      scene_gt_info.json  bbox, visib_fract, etc.
      scene_camera.json   cam_K intrinsics

Output (YOLO segmentation format)
-------
  <out-dir>/
    images/
      train/  <scene>_<frame>.png
      val/    <scene>_<frame>.png
    labels/
      train/  <scene>_<frame>.txt
      val/    <scene>_<frame>.txt
    dataset.yaml

Each label line:
  class_id  x1 y1  x2 y2  ...  xn yn     (normalised to [0, 1])

Usage
-----
  python training/bop_to_yolo.py \\
      --train-dir data/train_real_prepared \\
      --out-dir   data/yolo \\
      --val-frac  0.1

  # Dry-run (no file writes, just report stats):
  python training/bop_to_yolo.py --train-dir data/train_real_prepared --dry-run
"""

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration — must match download_and_filter.py
# ---------------------------------------------------------------------------

# TUDL (TUD-L) has 3 objects, BOP sequential IDs 1-3.
# All three are used for training -- no subset selection.
# Objects: dragon (1), frog (2), watering_can (3)
OBJ_NAMES: Dict[int, str] = {
    1: "dragon",
    2: "frog",
    3: "watering_can",
}

# YOLO class index: sorted BOP obj_id -> 0-based index
# 0 = dragon (1),  1 = frog (2),  2 = watering_can (3)
CLASS_MAP: Dict[int, int] = {
    obj_id: idx for idx, obj_id in enumerate(sorted(OBJ_NAMES))
}

# Polygon approximation epsilon as a fraction of the contour perimeter.
# Lower → more points (accurate), higher → fewer points (compact labels).
APPROX_EPS_FRAC = 0.003

# Minimum contour area in pixels to keep (filters out stray mask noise).
MIN_CONTOUR_AREA = 50

# Random seed for reproducible train/val split.
SPLIT_SEED = 42


# ---------------------------------------------------------------------------
# Mask → YOLO polygon
# ---------------------------------------------------------------------------

def mask_to_polygon(
    mask: np.ndarray,
    img_w: int,
    img_h: int,
) -> Optional[List[float]]:
    """
    Convert a binary mask (H×W, values 0/255) to a single normalised polygon.

    Returns a flat list  [x1, y1, x2, y2, ..., xn, yn]  normalised to [0, 1],
    or None if no valid contour was found.

    Strategy
    --------
    1. Find all external contours.
    2. Keep only the largest one (object silhouette; ignores holes/islands).
    3. Approximate with Douglas-Peucker (cv2.approxPolyDP).
    4. Normalise by image dimensions.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Largest contour by area
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None

    # Simplify
    perimeter = cv2.arcLength(largest, closed=True)
    epsilon = APPROX_EPS_FRAC * perimeter
    approx = cv2.approxPolyDP(largest, epsilon, closed=True)

    # Need at least 3 points for a valid polygon
    if len(approx) < 3:
        return None

    # Flatten and normalise: approx shape is (N, 1, 2)
    pts = approx.reshape(-1, 2).astype(float)
    pts[:, 0] /= img_w  # x
    pts[:, 1] /= img_h  # y
    # Clip to [0, 1] (masks occasionally bleed a pixel outside the image boundary)
    pts = np.clip(pts, 0.0, 1.0)

    return pts.flatten().tolist()


# ---------------------------------------------------------------------------
# Process one frame → list of YOLO label lines
# ---------------------------------------------------------------------------

def process_frame(
    scene_dir: Path,
    frame_key: str,
    annotations: List[dict],
    img_w: int,
    img_h: int,
) -> Tuple[Optional[Path], List[str]]:
    """
    Build YOLO label lines for one frame.

    Returns
    -------
    (image_path, label_lines)
      image_path: Path to the source image (None if not found)
      label_lines: list of YOLO label strings (one per visible object)
    """
    frame_id = int(frame_key)

    # Locate RGB image — TUDL train_real uses .png
    img_path: Optional[Path] = None
    for ext in (".png", ".jpg"):
        candidate = scene_dir / "rgb" / f"{frame_id:06d}{ext}"
        if candidate.exists():
            img_path = candidate
            break
    if img_path is None:
        return None, []

    label_lines: List[str] = []

    for gt_idx, ann in enumerate(annotations):
        obj_id = ann["obj_id"]
        if obj_id not in CLASS_MAP:
            continue  # Unknown object — skip gracefully

        class_id = CLASS_MAP[obj_id]

        # Load visibility mask
        mask_path = scene_dir / "mask_visib" / f"{frame_id:06d}_{gt_idx:06d}.png"
        if not mask_path.exists():
            continue

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        polygon = mask_to_polygon(mask, img_w, img_h)
        if polygon is None:
            continue

        coords_str = " ".join(f"{v:.6f}" for v in polygon)
        label_lines.append(f"{class_id} {coords_str}")

    return img_path, label_lines


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(
    train_dir: Path,
    out_dir: Path,
    val_frac: float = 0.1,
    dry_run: bool = False,
) -> None:
    """Walk all prepared scenes and produce YOLO-format labels + dataset.yaml."""

    # Build full list of (scene_dir, frame_key, annotations) for all frames
    print("Scanning scenes …")
    all_frames: List[Tuple[Path, str, List[dict]]] = []

    scene_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir())
    for scene_dir in scene_dirs:
        gt_path = scene_dir / "scene_gt.json"
        cam_path = scene_dir / "scene_camera.json"
        if not gt_path.exists() or not cam_path.exists():
            continue

        scene_gt: Dict[str, List[dict]] = json.loads(gt_path.read_text())

        for frame_key, annotations in scene_gt.items():
            # TUDL: all frames contain annotated objects — include all
            if annotations:
                all_frames.append((scene_dir, frame_key, annotations))

    print(f"  Found {len(all_frames)} frames across {len(scene_dirs)} scenes.")

    # Reproducible shuffle → train/val split
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(all_frames)
    n_val = max(1, int(len(all_frames) * val_frac))
    val_frames = set(range(len(all_frames) - n_val, len(all_frames)))
    print(f"  Split: {len(all_frames) - n_val} train / {n_val} val  (seed={SPLIT_SEED})")

    if dry_run:
        print("\n[dry-run] No files written.")
        return

    # Create output directories
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Image dimensions are read per-frame (TUDL real images: typically 640×480,
    # but reading dynamically handles any resolution).
    _img_dim_cache: Dict[Path, Tuple[int, int]] = {}

    def get_img_dims(scene_dir: Path, frame_id: int) -> Tuple[int, int]:
        """Read (w, h) from the first RGB image in the scene, caching the result."""
        if scene_dir not in _img_dim_cache:
            for ext in (".png", ".jpg"):
                p = scene_dir / "rgb" / f"{frame_id:06d}{ext}"
                if p.exists():
                    img = cv2.imread(str(p))
                    if img is not None:
                        _img_dim_cache[scene_dir] = (img.shape[1], img.shape[0])
                        break
            else:
                _img_dim_cache[scene_dir] = (640, 480)  # safe fallback
        return _img_dim_cache[scene_dir]

    stats = {"train": {"frames": 0, "instances": 0, "skipped": 0},
             "val":   {"frames": 0, "instances": 0, "skipped": 0}}

    print("\nConverting …")
    for i, (scene_dir, frame_key, annotations) in enumerate(tqdm(all_frames, desc="Frames", unit="fr")):
        split = "val" if i in val_frames else "train"

        # Unique filename: <scene_id>_<frame_id:06d>
        scene_id = scene_dir.name
        frame_id = int(frame_key)
        stem = f"{scene_id}_{frame_id:06d}"

        img_w, img_h = get_img_dims(scene_dir, int(frame_key))
        img_src, label_lines = process_frame(
            scene_dir, frame_key, annotations, img_w, img_h
        )

        if img_src is None or not label_lines:
            stats[split]["skipped"] += 1
            continue

        # Copy image (preserve original extension)
        img_dst = out_dir / "images" / split / f"{stem}{img_src.suffix}"
        shutil.copy2(img_src, img_dst)

        # Write label file
        lbl_dst = out_dir / "labels" / split / f"{stem}.txt"
        lbl_dst.write_text("\n".join(label_lines) + "\n")

        stats[split]["frames"] += 1
        stats[split]["instances"] += len(label_lines)

    # Write dataset.yaml
    yaml_path = out_dir / "dataset.yaml"
    yaml_content = _build_dataset_yaml(out_dir)
    yaml_path.write_text(yaml_content)
    print(f"\nWrote {yaml_path}")

    # Summary
    print("\n" + "=" * 50)
    print("Conversion complete")
    print("=" * 50)
    for split in ("train", "val"):
        s = stats[split]
        print(f"  {split:5s}: {s['frames']:>6} frames  |  {s['instances']:>7} instances")
    total_skip = stats["train"]["skipped"] + stats["val"]["skipped"]
    if total_skip:
        print(f"  skipped (no valid polygon): {total_skip}")
    print(f"\n  dataset.yaml  : {yaml_path}")
    print(f"  images/train  : {out_dir / 'images' / 'train'}")
    print(f"  images/val    : {out_dir / 'images' / 'val'}")
    print()
    print("Next step:")
    print(f"  yolo segment train data={yaml_path} model=yolo11n-seg.pt epochs=100 imgsz=640")


def _build_dataset_yaml(out_dir: Path) -> str:
    classes = [OBJ_NAMES[obj_id] for obj_id in sorted(OBJ_NAMES)]
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(classes))
    return (
        f"# TUDL (TUD-L) YOLO Segmentation Dataset (all 3 objects)\n"
        f"# Generated by training/bop_to_yolo.py\n"
        f"\n"
        f"path: {out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val:   images/val\n"
        f"\n"
        f"nc: {len(classes)}\n"
        f"names:\n"
        f"{names_block}\n"
        f"\n"
        f"# Class map (TUDL obj_id -> YOLO class index)\n"
        + "".join(
            f"# obj_{obj_id:06d} ({OBJ_NAMES[obj_id]}) -> {CLASS_MAP[obj_id]}\n"
            for obj_id in sorted(OBJ_NAMES)
        )
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--train-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "train_real_prepared",
        help="Path to prepared BOP train_real directory (default: data/train_real_prepared).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "yolo",
        help="Output directory for YOLO-format dataset (default: data/yolo).",
    )
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Fraction of frames to use for validation (default: 0.1).",
    )
    p.add_argument(
        "--approx-eps",
        type=float,
        default=APPROX_EPS_FRAC,
        help=(
            "Douglas-Peucker epsilon as fraction of contour perimeter. "
            f"Lower = more polygon points. (default: {APPROX_EPS_FRAC})"
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report stats without writing any files.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    global APPROX_EPS_FRAC
    APPROX_EPS_FRAC = args.approx_eps

    train_dir = args.train_dir.resolve()
    out_dir = args.out_dir.resolve()

    if not train_dir.exists():
        raise SystemExit(f"[error] Train directory not found: {train_dir}")

    print("=" * 55)
    print("TUDL BOP -> YOLO Segmentation Converter")
    print("=" * 55)
    print(f"  train-dir : {train_dir}")
    print(f"  out-dir   : {out_dir}")
    print(f"  val-frac  : {args.val_frac}")
    print(f"  approx-eps: {APPROX_EPS_FRAC}")
    print(f"  dry-run   : {args.dry_run}")
    print(f"  classes   :")
    for obj_id in sorted(OBJ_NAMES):
        print(f"    [{CLASS_MAP[obj_id]}] obj_{obj_id:06d}  {OBJ_NAMES[obj_id]}")
    print()

    convert(train_dir, out_dir, val_frac=args.val_frac, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
