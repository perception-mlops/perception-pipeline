#!/usr/bin/env python3
"""
Download and prepare the TUDL (TUD-L) dataset for YOLO segmentation training.

Downloads
---------
  tudl_base.zip        (3.39 kB)  — camera intrinsics + dataset metadata
  tudl_models.zip      (2.48 MB)  — 3D mesh models (.ply), needed for ICP downstream
  tudl_train_real.zip  (23.6 GB)  — real training images (8 lighting conditions)
  tudl_test_bop19.zip  (372 MB)   — official BOP19 evaluation subset

Prepare
-------
  After extraction, frames with insufficient object visibility are dropped.
  All 3 TUDL objects are used — no object-ID filtering needed.

  TUDL objects (BOP IDs):
    1 = dragon       (toy dragon/dinosaur figure)
    2 = frog         (toy frog figure)
    3 = watering_can (household watering can)

Usage
-----
  # Full pipeline (download → extract → prepare):
  python training/download_and_filter.py --data-dir data/raw

  # Skip download if zips are already on disk:
  python training/download_and_filter.py --data-dir data/raw --skip-download

  # HuggingFace token (only needed if the repo becomes gated):
  python training/download_and_filter.py --data-dir data/raw --token hf_xxx
"""

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REPO_ID = "bop-benchmark/tudl"
REPO_TYPE = "dataset"

# All 3 TUDL objects (BOP sequential IDs 1-3).
# Unlike YCBV, we train on every object — no subset selection needed.
OBJ_NAMES: Dict[int, str] = {
    1: "dragon",
    2: "frog",
    3: "watering_can",
}

# YOLO class index (0-based, sorted by BOP obj_id):
#   0 = driller (1),  1 = duck (2),  2 = can (3)
CLASS_MAP: Dict[int, int] = {
    obj_id: idx for idx, obj_id in enumerate(sorted(OBJ_NAMES))
}

FILES_TO_DOWNLOAD = [
    "tudl_base.zip",
    "tudl_models.zip",
    "tudl_train_real.zip",
    "tudl_test_bop19.zip",
]

# Minimum visibility fraction to keep an annotation (0–1).
# Heavily occluded instances produce poor segmentation labels.
MIN_VISIB_FRACT = 0.10


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_files(zip_dir: Path, token: Optional[str] = None) -> None:
    """Download required zip files from HuggingFace Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is not installed. Run:\n"
            "  pip install huggingface_hub"
        )

    zip_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES_TO_DOWNLOAD:
        dest = zip_dir / filename
        if dest.exists():
            print(f"  [skip]     {filename} — already on disk")
            continue

        print(f"  [download] {filename} …")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=filename,
            local_dir=str(zip_dir),
            local_dir_use_symlinks=False,
            token=token,
        )
        print(f"  [done]     {filename}")


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive, skipping if already done (idempotent)."""
    marker = dest_dir / f".extracted_{zip_path.stem}"
    if marker.exists():
        print(f"  [skip]    {zip_path.name} — already extracted")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [extract] {zip_path.name} → {dest_dir} …")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        total = len(members)
        for i, member in enumerate(members, 1):
            zf.extract(member, dest_dir)
            if i % 5000 == 0 or i == total:
                print(f"            {i}/{total} files extracted", end="\r")

    print()
    marker.touch()
    print(f"  [done]    {zip_path.name}")


def find_split_dir(raw_dir: Path, split_name: str) -> Optional[Path]:
    """
    Locate a BOP split directory (e.g. 'train_real') inside the extracted tree.

    BOP zips may extract to:
      raw_dir/train_real/         <- most common
      raw_dir/tudl/train_real/    <- some datasets wrap in dataset name
    """
    candidates = [
        raw_dir / split_name,
        raw_dir / "tudl" / split_name,
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def prepare_train_real(raw_real_dir: Path, prepared_dir: Path) -> Dict[str, int]:
    """
    Copy train_real frames, dropping annotations with visibility below threshold.

    Unlike YCBV, TUDL's train_real contains all 3 objects in every sequence —
    no object-ID filtering is required.  We only drop annotations that are
    nearly fully occluded (visib_fract < MIN_VISIB_FRACT) to avoid degenerate
    segmentation labels.

    Returns a summary dict: {scene_id: frames_kept}.
    """
    marker = prepared_dir / ".prepared"
    if marker.exists():
        print("  [skip] train_real already prepared — remove .prepared to redo")
        return {}

    prepared_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(p for p in raw_real_dir.iterdir() if p.is_dir())
    summary: Dict[str, int] = {}
    total_kept = 0
    total_scanned = 0

    for scene_dir in scene_dirs:
        gt_path = scene_dir / "scene_gt.json"
        gt_info_path = scene_dir / "scene_gt_info.json"
        cam_path = scene_dir / "scene_camera.json"

        if not gt_path.exists():
            continue

        with gt_path.open() as f:
            scene_gt: Dict[str, List] = json.load(f)
        with gt_info_path.open() as f:
            scene_gt_info: Dict[str, List] = json.load(f)
        with cam_path.open() as f:
            scene_camera: Dict[str, dict] = json.load(f)

        scene_id = scene_dir.name
        out_scene = prepared_dir / scene_id
        out_rgb = out_scene / "rgb"
        out_mask = out_scene / "mask_visib"
        out_rgb.mkdir(parents=True, exist_ok=True)
        out_mask.mkdir(parents=True, exist_ok=True)

        f_gt: Dict[str, List] = {}
        f_gt_info: Dict[str, List] = {}
        f_cam: Dict[str, dict] = {}

        for frame_id_str, annotations in scene_gt.items():
            total_scanned += 1
            gt_info_list = scene_gt_info.get(frame_id_str, [])

            # Drop per-annotation entries with visib_fract below threshold.
            kept_anns = []
            kept_info = []
            kept_indices: List[int] = []
            for idx, (ann, info) in enumerate(
                zip(annotations, gt_info_list or [{}] * len(annotations))
            ):
                if info.get("visib_fract", 1.0) < MIN_VISIB_FRACT:
                    continue
                kept_anns.append(ann)
                kept_info.append(info)
                kept_indices.append(idx)

            if not kept_anns:
                continue  # All annotations below visibility threshold — skip frame

            f_gt[frame_id_str] = kept_anns
            f_gt_info[frame_id_str] = kept_info
            f_cam[frame_id_str] = scene_camera[frame_id_str]

            frame_id = int(frame_id_str)

            # Copy RGB image (train_real uses .png)
            for ext in (".png", ".jpg"):
                src_img = scene_dir / "rgb" / f"{frame_id:06d}{ext}"
                if src_img.exists():
                    shutil.copy2(src_img, out_rgb / src_img.name)
                    break

            # Copy mask_visib for kept annotations.
            # Original index (orig_idx) is preserved so mask filenames stay
            # consistent with the scene_gt.json annotation indices.
            for orig_idx in kept_indices:
                mask_name = f"{frame_id:06d}_{orig_idx:06d}.png"
                src_mask = scene_dir / "mask_visib" / mask_name
                if src_mask.exists():
                    shutil.copy2(src_mask, out_mask / mask_name)

        if not f_gt:
            shutil.rmtree(out_scene, ignore_errors=True)
            continue

        # Write filtered JSON files
        with (out_scene / "scene_gt.json").open("w") as f:
            json.dump(f_gt, f)
        with (out_scene / "scene_gt_info.json").open("w") as f:
            json.dump(f_gt_info, f)
        with (out_scene / "scene_camera.json").open("w") as f:
            json.dump(f_cam, f)

        kept = len(f_gt)
        total_kept += kept
        summary[scene_id] = kept
        print(f"  scene {scene_id}: kept {kept:>5} frames")

    print(
        f"\n  Preparation complete: {total_kept}/{total_scanned} frames retained"
        f" across {len(summary)} scenes."
    )
    marker.touch()
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "raw",
        help=(
            "Root directory for raw downloaded data. "
            "Zips go in <data-dir>/zips/, extraction in <data-dir>/extracted/. "
            "(default: <repo>/data/raw)"
        ),
    )
    p.add_argument(
        "--prepared-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for the prepared training split. "
            "(default: <data-dir>/../train_real_prepared)"
        ),
    )
    p.add_argument(
        "--token",
        default=None,
        help="HuggingFace access token (only needed if the dataset is gated).",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download step — zips must already exist in <data-dir>/zips/.",
    )
    p.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip extraction step — raw dirs must already exist.",
    )
    p.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip preparation step.",
    )
    p.add_argument(
        "--min-visib",
        type=float,
        default=MIN_VISIB_FRACT,
        help=(
            "Minimum visibility fraction [0–1] for an annotation to be kept. "
            f"(default: {MIN_VISIB_FRACT})"
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    data_dir: Path = args.data_dir.resolve()
    zip_dir = data_dir / "zips"
    raw_dir = data_dir / "extracted"
    prepared_dir = (
        args.prepared_dir.resolve()
        if args.prepared_dir
        else data_dir.parent / "train_real_prepared"
    )

    # Allow overriding MIN_VISIB_FRACT via CLI
    global MIN_VISIB_FRACT
    MIN_VISIB_FRACT = args.min_visib

    print("=" * 60)
    print("TUDL (TUD-L) BOP Dataset — Download & Prepare")
    print("=" * 60)
    print(f"  data dir     : {data_dir}")
    print(f"  zip dir      : {zip_dir}")
    print(f"  raw dir      : {raw_dir}")
    print(f"  prepared dir : {prepared_dir}")
    print(f"  objects (all 3):")
    for obj_id in sorted(OBJ_NAMES):
        print(f"    [{CLASS_MAP[obj_id]}] obj_{obj_id:06d}  {OBJ_NAMES[obj_id]}")
    print(f"  min visibility: {MIN_VISIB_FRACT}")
    print()

    # ------------------------------------------------------------------
    # Step 1 — Download
    # ------------------------------------------------------------------
    if not args.skip_download:
        print("Step 1/3 — Download")
        download_files(zip_dir, token=args.token)
        print()
    else:
        print("Step 1/3 — Download [skipped]")

    # ------------------------------------------------------------------
    # Step 2 — Extract
    # ------------------------------------------------------------------
    if not args.skip_extract:
        print("Step 2/3 — Extraction")
        for zip_name in FILES_TO_DOWNLOAD:
            zip_path = zip_dir / zip_name
            if not zip_path.exists():
                print(f"  [warn] {zip_name} not found — skipping")
                continue
            extract_zip(zip_path, raw_dir)
        print()
    else:
        print("Step 2/3 — Extraction [skipped]")

    # ------------------------------------------------------------------
    # Step 3 — Prepare train_real
    # ------------------------------------------------------------------
    if not args.skip_prepare:
        print("Step 3/3 — Prepare train_real")
        raw_real = find_split_dir(raw_dir, "train_real")
        if raw_real is None:
            print(
                "  [error] Could not locate train_real/ after extraction.\n"
                f"  Searched inside: {raw_dir}\n"
                "  Check that tudl_train_real.zip was extracted successfully."
            )
            return
        prepare_train_real(raw_real, prepared_dir)
        print()
    else:
        print("Step 3/3 — Preparation [skipped]")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("=" * 60)
    print("All done. Directory layout:")
    raw_models = find_split_dir(raw_dir, "models") or (raw_dir / "models")
    raw_test = find_split_dir(raw_dir, "test") or (raw_dir / "test")
    print(f"  Mesh models    : {raw_models}")
    print(f"  Prepared train : {prepared_dir}")
    print(f"  Test (BOP19)   : {raw_test}")
    print()
    print("Next step:")
    print("  python training/bop_to_yolo.py --train-dir <prepared-dir> --out-dir data/yolo")


if __name__ == "__main__":
    main()
