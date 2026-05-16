#!/usr/bin/env python3.10
"""
ycb_to_rosbag.py
Convert a YCB-Video BOP-format test scene into a rosbag2 (SQLite3) bag.

IMPORTANT: Must be run with python3.10 (ROS2 Humble target interpreter).
  python3.10 ycb_to_rosbag.py --scene_dir <path> --output <bag_dir>

------------------------------------------------------------------------------
Dataset download (run once):
  The YCB-V BOP test split is split into three archives. Download all three
  into /home/ros/data/ycbv/:

    cd /home/ros/data/ycbv

    # 1. Base archive (GT annotations, scene_camera.json, scene_gt.json)
    wget https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_base.zip
    unzip ycbv_base.zip && rm ycbv_base.zip

    # 2. Test images - BOP19 evaluation subset (~660 MB)
    wget https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_test_bop19.zip
    unzip ycbv_test_bop19.zip && rm ycbv_test_bop19.zip

    # 3. 3D mesh models (~525 MB, needed by pose_estimator node)
    wget https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_models.zip
    unzip ycbv_models.zip && rm ycbv_models.zip

  After extraction, the layout is:
    /home/ros/data/ycbv/
    ├── models/               ← .ply files used by pose_estimator
    │   ├── obj_000001.ply
    │   └── ...
    └── test/
        ├── 000048/           ← scene directory (6-digit zero-padded)
        │   ├── rgb/          ← 000001.png ...
        │   ├── depth/        ← 000001.png (uint16, mm * depth_scale = mm)
        │   ├── mask_visib/   ← 000001_000000.png (binary, per-object)
        │   ├── scene_camera.json
        │   └── scene_gt.json
        └── 000049/
            └── ...

  Typical usage – convert scene 000049:
    source /opt/ros/humble/setup.bash
    python3.10 ycb_to_rosbag.py \
        --scene_dir /home/ros/data/ycbv/test/000049 \
        --output    /home/ros/data/ycbv_bag/scene_049 \
        --fps 10

  Then play with:
    ros2 bag play /home/ros/data/ycbv_bag/scene_049 --loop

------------------------------------------------------------------------------
Published topics:
  /camera/color/image_raw          sensor_msgs/msg/Image      (bgr8)
  /camera/aligned_depth/image_raw  sensor_msgs/msg/Image      (32FC1, metres)
  /camera/camera_info              sensor_msgs/msg/CameraInfo
  /ground_truth/segmentation       sensor_msgs/msg/Image      (mono16)
      pixel value = obj_id from scene_gt.json (0 = background)
      Packed as uint16, one channel.  downstream segmentation_provider reads
      this and emits vision_msgs/Detection2DArray per unique non-zero id.

BOP depth convention:
  depth_metres = depth_raw_uint16 * depth_scale / 1000.0
  where depth_scale comes from scene_camera.json (typically 0.1 for YCBV,
  meaning raw values are in units of 0.1 mm → * 0.1 / 1000.0 = metres).
------------------------------------------------------------------------------
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# ROS2 / rosbag2 imports – these require python3.10 with ROS2 Humble sourced
try:
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import Header
except ImportError as exc:
    sys.exit(
        f"[ERROR] {exc}\n"
        "Make sure you sourced /opt/ros/humble/setup.bash and are using python3.10."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ns_to_ros_time(ns: int) -> Time:
    t = Time()
    t.sec = int(ns // 1_000_000_000)
    t.nanosec = int(ns % 1_000_000_000)
    return t


def make_header(stamp: Time, frame_id: str) -> Header:
    h = Header()
    h.stamp = stamp
    h.frame_id = frame_id
    return h


def bgr_to_image_msg(bgr: np.ndarray, stamp: Time, frame_id: str) -> Image:
    msg = Image()
    msg.header = make_header(stamp, frame_id)
    msg.height = bgr.shape[0]
    msg.width = bgr.shape[1]
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = bgr.shape[1] * 3
    msg.data = bgr.flatten().tobytes()
    return msg


def depth_to_image_msg(depth_m: np.ndarray, stamp: Time, frame_id: str) -> Image:
    """Publish depth as 32FC1 (float32, metres)."""
    depth_f32 = depth_m.astype(np.float32)
    msg = Image()
    msg.header = make_header(stamp, frame_id)
    msg.height = depth_f32.shape[0]
    msg.width = depth_f32.shape[1]
    msg.encoding = "32FC1"
    msg.is_bigendian = False
    msg.step = depth_f32.shape[1] * 4
    msg.data = depth_f32.flatten().tobytes()
    return msg


def seg_to_image_msg(seg: np.ndarray, stamp: Time, frame_id: str) -> Image:
    """Publish combined segmentation mask as mono16 (uint16, pixel = obj_id)."""
    seg_u16 = seg.astype(np.uint16)
    msg = Image()
    msg.header = make_header(stamp, frame_id)
    msg.height = seg_u16.shape[0]
    msg.width = seg_u16.shape[1]
    msg.encoding = "mono16"
    msg.is_bigendian = False
    msg.step = seg_u16.shape[1] * 2
    msg.data = seg_u16.flatten().tobytes()
    return msg


def camera_info_from_K(K_flat: list, width: int, height: int,
                        stamp: Time, frame_id: str) -> CameraInfo:
    ci = CameraInfo()
    ci.header = make_header(stamp, frame_id)
    ci.width = width
    ci.height = height
    ci.distortion_model = "plumb_bob"
    ci.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    ci.k = [float(v) for v in K_flat]   # row-major 3x3
    # Rectification matrix = identity (already rectified)
    ci.r = [1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0]
    # Projection matrix P = [K | 0]
    ci.p = [ci.k[0], ci.k[1], ci.k[2], 0.0,
            ci.k[3], ci.k[4], ci.k[5], 0.0,
            ci.k[6], ci.k[7], ci.k[8], 0.0]
    return ci


# ---------------------------------------------------------------------------
# Mask loading
# ---------------------------------------------------------------------------

def load_combined_seg_mask(mask_visib_dir: Path, frame_id: int,
                           scene_gt_frame: list,
                           ref_shape: tuple) -> np.ndarray:
    """
    Build a uint16 segmentation mask for one frame.
    pixel value = obj_id  (from scene_gt.json), 0 = background.

    mask_visib files: {frame_id:06d}_{obj_idx:06d}.png  (binary: 255 / 0)
    """
    seg = np.zeros(ref_shape, dtype=np.uint16)

    for obj_idx, obj_entry in enumerate(scene_gt_frame):
        obj_id = int(obj_entry["obj_id"])
        mask_path = mask_visib_dir / f"{frame_id:06d}_{obj_idx:06d}.png"
        if not mask_path.exists():
            print(f"  [WARN] mask not found: {mask_path}", file=sys.stderr)
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"  [WARN] could not read mask: {mask_path}", file=sys.stderr)
            continue
        # mask == 255 where object is visible
        seg[mask > 0] = obj_id

    return seg


# ---------------------------------------------------------------------------
# Writer setup
# ---------------------------------------------------------------------------

TOPICS = [
    ("/camera/color/image_raw",         "sensor_msgs/msg/Image"),
    ("/camera/aligned_depth/image_raw", "sensor_msgs/msg/Image"),
    ("/camera/camera_info",             "sensor_msgs/msg/CameraInfo"),
    ("/ground_truth/segmentation",      "sensor_msgs/msg/Image"),
]


def create_writer(output_path: str) -> rosbag2_py.SequentialWriter:
    writer = rosbag2_py.SequentialWriter()
    storage_options = rosbag2_py._storage.StorageOptions(
        uri=output_path, storage_id="sqlite3"
    )
    converter_options = rosbag2_py._storage.ConverterOptions("", "")
    writer.open(storage_options, converter_options)

    for topic_name, topic_type in TOPICS:
        meta = rosbag2_py._storage.TopicMetadata(
            name=topic_name,
            type=topic_type,
            serialization_format="cdr",
        )
        writer.create_topic(meta)

    return writer


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert_scene(scene_dir: Path, output_path: str, fps: float,
                  optical_frame: str, start_scene_id: int) -> None:
    rgb_dir       = scene_dir / "rgb"
    depth_dir     = scene_dir / "depth"
    mask_dir      = scene_dir / "mask_visib"
    cam_json      = scene_dir / "scene_camera.json"
    gt_json       = scene_dir / "scene_gt.json"

    for required in (rgb_dir, depth_dir, cam_json, gt_json):
        if not required.exists():
            sys.exit(f"[ERROR] Missing required path: {required}")

    has_masks = mask_dir.exists()
    if not has_masks:
        print("[WARN] mask_visib/ not found – segmentation topic will be all zeros.",
              file=sys.stderr)

    with open(cam_json) as f:
        scene_camera: dict = json.load(f)
    with open(gt_json) as f:
        scene_gt: dict = json.load(f)

    # Sorted frame ids from scene_camera.json (keys are strings)
    frame_ids = sorted(scene_camera.keys(), key=lambda x: int(x))
    total = len(frame_ids)
    print(f"[INFO] Scene: {scene_dir.name}  |  frames: {total}  |  fps: {fps}")

    period_ns = int(1_000_000_000 / fps)
    # Start timestamp offset so multiple bags can be concatenated cleanly
    t0_ns = start_scene_id * total * period_ns

    writer = create_writer(output_path)

    for i, fid_str in enumerate(frame_ids):
        fid = int(fid_str)
        cam = scene_camera[fid_str]
        K_flat      = cam["cam_K"]        # 9-element list, row-major
        depth_scale = float(cam.get("depth_scale", 1.0))

        timestamp_ns = t0_ns + i * period_ns
        stamp = ns_to_ros_time(timestamp_ns)

        # --- RGB ---
        rgb_path = rgb_dir / f"{fid:06d}.png"
        bgr = cv2.imread(str(rgb_path))
        if bgr is None:
            print(f"[WARN] RGB missing: {rgb_path}", file=sys.stderr)
            continue
        h, w = bgr.shape[:2]

        # --- Depth ---
        depth_path = depth_dir / f"{fid:06d}.png"
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            print(f"[WARN] Depth missing: {depth_path}", file=sys.stderr)
            continue
        # BOP convention: depth_metres = raw * depth_scale / 1000
        depth_m = depth_raw.astype(np.float32) * depth_scale / 1000.0

        # --- Segmentation mask ---
        if has_masks and fid_str in scene_gt:
            seg = load_combined_seg_mask(mask_dir, fid, scene_gt[fid_str],
                                         ref_shape=(h, w))
        else:
            seg = np.zeros((h, w), dtype=np.uint16)

        # --- Build messages ---
        rgb_msg   = bgr_to_image_msg(bgr, stamp, optical_frame)
        depth_msg = depth_to_image_msg(depth_m, stamp, optical_frame)
        seg_msg   = seg_to_image_msg(seg, stamp, optical_frame)
        ci_msg    = camera_info_from_K(K_flat, w, h, stamp, optical_frame)

        # --- Write ---
        writer.write("/camera/color/image_raw",
                     serialize_message(rgb_msg), timestamp_ns)
        writer.write("/camera/aligned_depth/image_raw",
                     serialize_message(depth_msg), timestamp_ns)
        writer.write("/camera/camera_info",
                     serialize_message(ci_msg), timestamp_ns)
        writer.write("/ground_truth/segmentation",
                     serialize_message(seg_msg), timestamp_ns)

        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"  [{i+1}/{total}] frame {fid:06d}  t={timestamp_ns/1e9:.3f}s")

    # writer closes on garbage collection, but be explicit
    del writer
    print(f"[INFO] Bag written to: {output_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert a YCB-Video BOP scene to a rosbag2 bag.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--scene_dir", required=True, type=Path,
        help="Path to one BOP scene directory (e.g. ~/data/ycbv/test/000048).",
    )
    p.add_argument(
        "--output", required=True,
        help="Output rosbag2 directory (will be created, must not exist).",
    )
    p.add_argument(
        "--fps", type=float, default=10.0,
        help="Playback frame rate to embed in timestamps (default: 10).",
    )
    p.add_argument(
        "--optical_frame", default="camera_color_optical_frame",
        help="TF frame id for all image/camera_info messages.",
    )
    p.add_argument(
        "--start_scene_id", type=int, default=0,
        help="Used to offset timestamps when converting multiple scenes; "
             "set to scene index to avoid timestamp collisions.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    scene_dir = args.scene_dir.expanduser().resolve()
    if not scene_dir.is_dir():
        sys.exit(f"[ERROR] scene_dir does not exist: {scene_dir}")

    output = str(Path(args.output).expanduser().resolve())
    if Path(output).exists():
        sys.exit(
            f"[ERROR] Output path already exists: {output}\n"
            "Delete it first or choose a different path."
        )

    convert_scene(
        scene_dir=scene_dir,
        output_path=output,
        fps=args.fps,
        optical_frame=args.optical_frame,
        start_scene_id=args.start_scene_id,
    )


if __name__ == "__main__":
    main()
