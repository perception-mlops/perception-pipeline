#!/usr/bin/env python3
"""
Convert BOP-format test scenes to ROS 2 rosbags for use with TUDL perception testing.

Topics published
----------------
  Perception inputs (required for ICP pipeline):
    /camera/image_raw          sensor_msgs/Image      BGR8   — colour image for YOLO
    /camera/depth/image_raw    sensor_msgs/Image      mono16 — depth image (mm, 16-bit)
    /camera/camera_info        sensor_msgs/CameraInfo        — intrinsics (fx,fy,cx,cy)

  Ground-truth (for evaluation only, prefixed gt/):
    /gt/pose                   geometry_msgs/PoseArray       — one Pose per object in frame
                                                               (model-to-camera, R+t from scene_gt.json)
    /gt/mask                   sensor_msgs/Image      mono8  — full object silhouette mask
    /gt/mask_visib             sensor_msgs/Image      mono8  — visible-only mask
    /gt/meta                   std_msgs/String        JSON   — bbox_obj, bbox_visib, px_counts,
                                                               visib_fract, obj_id per object

The bags are intended for replay with:
  ros2 bag play <bag_dir> --loop

Usage
-----
  # Convert all 3 test scenes (default):
  python3.10 training/bop_to_rosbag.py

  # Convert a specific scene only:
  python3.10 training/bop_to_rosbag.py --scenes 000001

  # Custom paths:
  python3.10 training/bop_to_rosbag.py --test-dir data/raw/extracted/test \
                                        --out-dir  data/raw/extracted/test

  # Control playback rate (stamps are set to simulate this FPS):
  python3.10 training/bop_to_rosbag.py --fps 10

NOTE: Must be run with python3.10 (ROS 2 Humble):
  python3.10 training/bop_to_rosbag.py
"""

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

# ---------------------------------------------------------------------------
# ROS 2 imports — requires python3.10 and sourced ROS 2 Humble
# ---------------------------------------------------------------------------
ROS_PYTHON = "/opt/ros/humble/local/lib/python3.10/dist-packages"
if ROS_PYTHON not in sys.path:
    sys.path.insert(0, ROS_PYTHON)

try:
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image, CameraInfo
    from std_msgs.msg import String
    from geometry_msgs.msg import PoseArray, Pose, Point, Quaternion
    from builtin_interfaces.msg import Time
except ImportError as e:
    sys.exit(
        f"Import error: {e}\n"
        "Run this script with python3.10:\n"
        "  python3.10 training/bop_to_rosbag.py"
    )

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_TEST_DIR = REPO_ROOT / "data" / "raw" / "extracted" / "test"
DEFAULT_SCENES   = ["000001", "000002", "000003"]
DEFAULT_FPS      = 10.0

# Perception input topics
IMAGE_TOPIC      = "/camera/image_raw"
DEPTH_TOPIC      = "/camera/depth/image_raw"
INFO_TOPIC       = "/camera/camera_info"

# Ground-truth topics (evaluation only)
GT_POSE_TOPIC    = "/gt/pose"
GT_MASK_TOPIC    = "/gt/mask"
GT_MASK_VIS_TOPIC= "/gt/mask_visib"
GT_META_TOPIC    = "/gt/meta"

FRAME_ID         = "camera_optical_frame"

# TUDL BOP object ID → class name
OBJ_NAMES = {1: "dragon", 2: "frog", 3: "watering_can"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ns_from_sec(sec: float) -> int:
    return int(sec * 1e9)


def _ros_time(ns: int) -> Time:
    t = Time()
    t.sec  = ns // 10**9
    t.nanosec = ns % 10**9
    return t


def build_camera_info(cam_k: list, width: int, height: int, stamp: Time) -> CameraInfo:
    """Construct a CameraInfo message from a BOP cam_K matrix (3×3 flattened, row-major)."""
    msg = CameraInfo()
    msg.header.stamp    = stamp
    msg.header.frame_id = FRAME_ID
    msg.width  = width
    msg.height = height

    fx, cx = cam_k[0], cam_k[2]
    fy, cy = cam_k[4], cam_k[5]

    # Row-major 3×3 camera matrix
    msg.k = [fx, 0.0, cx,
             0.0, fy, cy,
             0.0, 0.0, 1.0]

    # Rectification matrix (identity for monocular)
    msg.r = [1.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0]

    # 3×4 projection matrix (no baseline for monocular)
    msg.p = [fx, 0.0, cx, 0.0,
             0.0, fy, cy, 0.0,
             0.0, 0.0, 1.0, 0.0]

    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]  # TUDL test images are undistorted

    return msg


def _decode_png_rows(raw: bytes):
    """Decode a PNG file from raw bytes. Returns (width, height, bit_depth, color_type, rows)."""
    assert raw[:8] == b'\x89PNG\r\n\x1a\n', "Not a PNG"
    width, height = struct.unpack('>II', raw[16:24])
    bit_depth  = raw[24]
    color_type = raw[25]

    offset = 8
    idat_chunks = []
    while offset < len(raw):
        chunk_len  = struct.unpack('>I', raw[offset:offset+4])[0]
        chunk_type = raw[offset+4:offset+8]
        chunk_data = raw[offset+8:offset+8+chunk_len]
        if chunk_type == b'IDAT':
            idat_chunks.append(chunk_data)
        elif chunk_type == b'IEND':
            break
        offset += 12 + chunk_len

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 3)
    bytes_per_sample = bit_depth // 8
    stride = width * channels * bytes_per_sample

    raw_pixels = zlib.decompress(b''.join(idat_chunks))
    rows = []
    pos = 0
    for _ in range(height):
        filter_byte = raw_pixels[pos]
        pos += 1
        row_data = bytearray(raw_pixels[pos:pos+stride])
        pos += stride

        bpp = channels * bytes_per_sample
        if filter_byte == 0:
            pass
        elif filter_byte == 1:  # Sub
            for i in range(bpp, len(row_data)):
                row_data[i] = (row_data[i] + row_data[i - bpp]) & 0xFF
        elif filter_byte == 2:  # Up
            if rows:
                prev = rows[-1]
                for i in range(len(row_data)):
                    row_data[i] = (row_data[i] + prev[i]) & 0xFF
        elif filter_byte == 3:  # Average
            prev = rows[-1] if rows else bytes(stride)
            for i in range(len(row_data)):
                a = row_data[i - bpp] if i >= bpp else 0
                b = prev[i]
                row_data[i] = (row_data[i] + (a + b) // 2) & 0xFF
        elif filter_byte == 4:  # Paeth
            prev = rows[-1] if rows else bytes(stride)
            for i in range(len(row_data)):
                a = row_data[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p  = a + b - c
                pa = abs(p - a); pb_ = abs(p - b); pc = abs(p - c)
                pr = a if pa <= pb_ and pa <= pc else (b if pb_ <= pc else c)
                row_data[i] = (row_data[i] + pr) & 0xFF
        rows.append(bytes(row_data))

    return width, height, bit_depth, color_type, rows


def build_image_msg(img_path: Path, stamp: Time) -> Image:
    """Read an RGB/RGBA PNG and pack it into a sensor_msgs/Image (BGR8)."""
    raw = img_path.read_bytes()
    width, height, _, color_type, rows = _decode_png_rows(raw)
    channels = 4 if color_type == 6 else 3  # RGBA or RGB

    bgr_rows = []
    for row in rows:
        bgr_row = bytearray(width * 3)
        for x in range(width):
            r = row[x * channels + 0]
            g = row[x * channels + 1]
            b = row[x * channels + 2]
            bgr_row[x * 3 + 0] = b
            bgr_row[x * 3 + 1] = g
            bgr_row[x * 3 + 2] = r
        bgr_rows.append(bytes(bgr_row))

    msg = Image()
    msg.header.stamp    = stamp
    msg.header.frame_id = FRAME_ID
    msg.height   = height
    msg.width    = width
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step     = width * 3
    msg.data     = b''.join(bgr_rows)
    return msg


def build_depth_msg(depth_path: Path, stamp: Time, depth_scale: float = 1.0) -> Image:
    """
    Read a 16-bit grayscale PNG depth image and pack it into sensor_msgs/Image (16UC1).

    BOP depth images store depth in millimetres * depth_scale.  For TUDL test,
    depth_scale=1.0 so pixel values are already in mm, which is the ROS convention
    for 16UC1 depth images used with depth_image_proc.
    """
    raw = depth_path.read_bytes()
    width, height, bit_depth, _, rows = _decode_png_rows(raw)
    assert bit_depth == 16, f"Expected 16-bit depth PNG, got {bit_depth}-bit: {depth_path}"

    # rows contain big-endian 16-bit values; ROS expects little-endian
    le_rows = []
    for row in rows:
        le_row = bytearray(len(row))
        for x in range(width):
            hi = row[x * 2]
            lo = row[x * 2 + 1]
            # Big-endian PNG → little-endian ROS
            val = (hi << 8) | lo
            if depth_scale != 1.0:
                val = int(val * depth_scale)
            le_row[x * 2]     = val & 0xFF
            le_row[x * 2 + 1] = (val >> 8) & 0xFF
        le_rows.append(bytes(le_row))

    msg = Image()
    msg.header.stamp    = stamp
    msg.header.frame_id = FRAME_ID
    msg.height   = height
    msg.width    = width
    msg.encoding = "16UC1"   # standard ROS depth encoding, values in mm
    msg.is_bigendian = False
    msg.step     = width * 2
    msg.data     = b''.join(le_rows)
    return msg


def build_mono8_msg(mask_path: Path, stamp: Time, topic_frame_id: str = FRAME_ID) -> Image:
    """Read an 8-bit grayscale PNG mask and pack it into sensor_msgs/Image (mono8)."""
    raw = mask_path.read_bytes()
    width, height, _, _, rows = _decode_png_rows(raw)

    msg = Image()
    msg.header.stamp    = stamp
    msg.header.frame_id = topic_frame_id
    msg.height   = height
    msg.width    = width
    msg.encoding = "mono8"
    msg.is_bigendian = False
    msg.step     = width
    msg.data     = b''.join(rows)
    return msg


def _rot_to_quaternion(R: list) -> Quaternion:
    """
    Convert a 3×3 rotation matrix (9-element row-major list) to a quaternion.
    Uses the Shepperd method for numerical stability.
    """
    r = R
    # Trace
    t = r[0] + r[4] + r[8]  # R[0,0]+R[1,1]+R[2,2]
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        w = 0.25 / s
        x = (r[7] - r[5]) * s   # R[2,1]-R[1,2]
        y = (r[2] - r[6]) * s   # R[0,2]-R[2,0]
        z = (r[3] - r[1]) * s   # R[1,0]-R[0,1]
    elif r[0] > r[4] and r[0] > r[8]:
        s = 2.0 * math.sqrt(1.0 + r[0] - r[4] - r[8])
        w = (r[7] - r[5]) / s
        x = 0.25 * s
        y = (r[1] + r[3]) / s
        z = (r[2] + r[6]) / s
    elif r[4] > r[8]:
        s = 2.0 * math.sqrt(1.0 + r[4] - r[0] - r[8])
        w = (r[2] - r[6]) / s
        x = (r[1] + r[3]) / s
        y = 0.25 * s
        z = (r[5] + r[7]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[8] - r[0] - r[4])
        w = (r[3] - r[1]) / s
        x = (r[2] + r[6]) / s
        y = (r[5] + r[7]) / s
        z = 0.25 * s
    q = Quaternion()
    q.x, q.y, q.z, q.w = x, y, z, w
    return q


def build_gt_pose_msg(gt_list: list, stamp: Time) -> PoseArray:
    """
    Build a PoseArray from a scene_gt.json frame entry.

    Each Pose represents the model-to-camera transform for one object:
      position    = cam_t_m2c  (mm, in camera frame)
      orientation = cam_R_m2c  (as quaternion)

    The obj_id is NOT directly stored in PoseArray (use /gt/meta for that).
    Poses are in the same order as the gt_list entries.
    """
    msg = PoseArray()
    msg.header.stamp    = stamp
    msg.header.frame_id = FRAME_ID
    for entry in gt_list:
        pose = Pose()
        t = entry["cam_t_m2c"]  # [tx, ty, tz] in mm
        pose.position = Point(x=t[0], y=t[1], z=t[2])
        pose.orientation = _rot_to_quaternion(entry["cam_R_m2c"])
        msg.poses.append(pose)
    return msg


def build_gt_meta_msg(gt_list: list, gt_info_list: list, stamp: Time) -> String:
    """
    Build a JSON String message containing all GT metadata for a frame.

    Structure (list of objects in frame order)::

        [
          {
            "obj_id":       1,
            "obj_name":     "dragon",
            "bbox_obj":     [x, y, w, h],   # full silhouette bbox (x,y = top-left)
            "bbox_visib":   [x, y, w, h],   # visible-part bbox
            "px_count_all":   int,           # full silhouette pixel count (no occlusion)
            "px_count_valid": int,           # subset with valid depth sensor reading
            "px_count_visib": int,           # subset not occluded by other objects
            "visib_fract":  float,           # px_count_visib / px_count_all
            "cam_R_m2c":    [9 floats],      # rotation matrix row-major
            "cam_t_m2c":    [3 floats]       # translation in mm
          },
          ...
        ]
    """
    objects = []
    for gt_entry, info_entry in zip(gt_list, gt_info_list):
        obj_id = gt_entry["obj_id"]
        objects.append({
            "obj_id":         obj_id,
            "obj_name":       OBJ_NAMES.get(obj_id, f"obj_{obj_id:06d}"),
            "bbox_obj":       info_entry["bbox_obj"],
            "bbox_visib":     info_entry["bbox_visib"],
            "px_count_all":   info_entry["px_count_all"],
            "px_count_valid": info_entry["px_count_valid"],
            "px_count_visib": info_entry["px_count_visib"],
            "visib_fract":    info_entry["visib_fract"],
            "cam_R_m2c":      gt_entry["cam_R_m2c"],
            "cam_t_m2c":      gt_entry["cam_t_m2c"],
        })
    msg = String()
    msg.data = json.dumps(objects)
    return msg


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def convert_scene(scene_dir: Path, out_bag_dir: Path, fps: float) -> None:
    rgb_dir      = scene_dir / "rgb"
    depth_dir    = scene_dir / "depth"
    mask_dir     = scene_dir / "mask"
    mask_vis_dir = scene_dir / "mask_visib"
    cam_json     = scene_dir / "scene_camera.json"
    gt_json      = scene_dir / "scene_gt.json"
    gt_info_json = scene_dir / "scene_gt_info.json"

    if not rgb_dir.exists():
        raise FileNotFoundError(f"No rgb/ in {scene_dir}")
    if not cam_json.exists():
        raise FileNotFoundError(f"No scene_camera.json in {scene_dir}")

    with open(cam_json)     as f: cam_data     = json.load(f)
    with open(gt_json)      as f: gt_data      = json.load(f)
    with open(gt_info_json) as f: gt_info_data = json.load(f)

    has_depth    = depth_dir.exists()
    has_mask     = mask_dir.exists()
    has_mask_vis = mask_vis_dir.exists()

    # Collect frames sorted by numeric stem
    frames = sorted(
        (p for p in rgb_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")),
        key=lambda p: int(p.stem)
    )
    if not frames:
        raise RuntimeError(f"No images found in {rgb_dir}")

    print(f"  Scene      : {scene_dir.name}  ({len(frames)} frames)")
    print(f"  Depth      : {'yes' if has_depth else 'NO'}")
    print(f"  Mask/visib : {'yes' if has_mask else 'NO'} / {'yes' if has_mask_vis else 'NO'}")
    print(f"  Output bag : {out_bag_dir}")

    # Create writer
    storage_opts = rosbag2_py.StorageOptions(uri=str(out_bag_dir), storage_id="sqlite3")
    conv_opts    = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    writer = rosbag2_py.SequentialWriter()
    writer.open(storage_opts, conv_opts)

    def reg(name, msg_type):
        writer.create_topic(rosbag2_py.TopicMetadata(
            name=name, type=msg_type, serialization_format="cdr"
        ))

    # Perception input topics
    reg(IMAGE_TOPIC, "sensor_msgs/msg/Image")
    reg(DEPTH_TOPIC, "sensor_msgs/msg/Image")
    reg(INFO_TOPIC,  "sensor_msgs/msg/CameraInfo")

    # Ground-truth topics
    reg(GT_POSE_TOPIC,     "geometry_msgs/msg/PoseArray")
    reg(GT_MASK_TOPIC,     "sensor_msgs/msg/Image")
    reg(GT_MASK_VIS_TOPIC, "sensor_msgs/msg/Image")
    reg(GT_META_TOPIC,     "std_msgs/msg/String")

    dt_ns = int(1e9 / fps)

    for fi, frame_path in enumerate(frames):
        frame_id_int = int(frame_path.stem)
        frame_key    = str(frame_id_int)
        ts_ns        = fi * dt_ns
        stamp        = _ros_time(ts_ns)

        # --- Camera intrinsics ---
        cam_entry   = cam_data.get(frame_key, cam_data[list(cam_data.keys())[0]])
        cam_k       = cam_entry["cam_K"]
        depth_scale = cam_entry.get("depth_scale", 1.0)
        raw_rgb     = frame_path.read_bytes()
        w, h        = struct.unpack('>II', raw_rgb[16:24])

        # --- Perception inputs ---
        writer.write(IMAGE_TOPIC, serialize_message(build_image_msg(frame_path, stamp)), ts_ns)
        writer.write(INFO_TOPIC,  serialize_message(build_camera_info(cam_k, w, h, stamp)), ts_ns)

        if has_depth:
            depth_path = depth_dir / frame_path.name
            if depth_path.exists():
                writer.write(DEPTH_TOPIC,
                             serialize_message(build_depth_msg(depth_path, stamp, depth_scale)),
                             ts_ns)

        # --- Ground-truth ---
        gt_list      = gt_data.get(frame_key, [])
        gt_info_list = gt_info_data.get(frame_key, [])

        if gt_list:
            writer.write(GT_POSE_TOPIC,
                         serialize_message(build_gt_pose_msg(gt_list, stamp)), ts_ns)
            writer.write(GT_META_TOPIC,
                         serialize_message(build_gt_meta_msg(gt_list, gt_info_list, stamp)), ts_ns)

        # Masks — one file per object: <frame_stem>_<obj_idx:06d>.png
        # We composite all objects into a single mask image (value = obj_id, 0 = background)
        if has_mask and gt_list:
            composite      = None
            composite_vis  = None
            mw2 = mh2 = vw = vh = 0
            for obj_idx, gt_entry in enumerate(gt_list):
                obj_id    = gt_entry["obj_id"]
                stem      = f"{frame_path.stem}_{obj_idx:06d}"
                mask_path = mask_dir / f"{stem}.png"
                mvis_path = mask_vis_dir / f"{stem}.png" if has_mask_vis else None

                if mask_path.exists():
                    mw2, mh2, _, _, mask_rows = _decode_png_rows(mask_path.read_bytes())
                    if composite is None:
                        composite = bytearray(mw2 * mh2)
                    for y, row in enumerate(mask_rows):
                        for x in range(mw2):
                            if row[x] > 0:
                                composite[y * mw2 + x] = obj_id

                if mvis_path and mvis_path.exists():
                    vw, vh, _, _, vis_rows = _decode_png_rows(mvis_path.read_bytes())
                    if composite_vis is None:
                        composite_vis = bytearray(vw * vh)
                    for y, row in enumerate(vis_rows):
                        for x in range(vw):
                            if row[x] > 0:
                                composite_vis[y * vw + x] = obj_id

            if composite is not None:
                mask_msg = Image()
                mask_msg.header.stamp    = stamp
                mask_msg.header.frame_id = FRAME_ID
                mask_msg.height   = mh2
                mask_msg.width    = mw2
                mask_msg.encoding = "mono8"
                mask_msg.is_bigendian = False
                mask_msg.step     = mw2
                mask_msg.data     = bytes(composite)
                writer.write(GT_MASK_TOPIC, serialize_message(mask_msg), ts_ns)

            if composite_vis is not None:
                vis_msg = Image()
                vis_msg.header.stamp    = stamp
                vis_msg.header.frame_id = FRAME_ID
                vis_msg.height   = vh
                vis_msg.width    = vw
                vis_msg.encoding = "mono8"
                vis_msg.is_bigendian = False
                vis_msg.step     = vw
                vis_msg.data     = bytes(composite_vis)
                writer.write(GT_MASK_VIS_TOPIC, serialize_message(vis_msg), ts_ns)

        if (fi + 1) % 50 == 0 or (fi + 1) == len(frames):
            print(f"    [{fi+1:>4}/{len(frames)}]  {frame_path.name}")

    del writer  # flushes and closes
    print(f"  Done. Bag written to {out_bag_dir}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--test-dir",
        type=Path,
        default=DEFAULT_TEST_DIR,
        help=f"Root directory containing BOP test scenes  (default: {DEFAULT_TEST_DIR})",
    )
    p.add_argument(
        "--scenes",
        nargs="+",
        default=DEFAULT_SCENES,
        help=f"Scene folder names to convert  (default: {DEFAULT_SCENES})",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output root for bags (default: same as --test-dir, bags placed inside each scene's parent)",
    )
    p.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"Simulated frame rate for bag timestamps  (default: {DEFAULT_FPS})",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = args.out_dir or args.test_dir

    print("=" * 60)
    print("BOP Test Scenes → ROS 2 Rosbag Conversion")
    print("=" * 60)
    print(f"  Test dir   : {args.test_dir}")
    print(f"  Scenes     : {args.scenes}")
    print(f"  FPS        : {args.fps}")
    print(f"  Perception : {IMAGE_TOPIC}, {DEPTH_TOPIC}, {INFO_TOPIC}")
    print(f"  GT topics  : {GT_POSE_TOPIC}, {GT_MASK_TOPIC}, {GT_MASK_VIS_TOPIC}, {GT_META_TOPIC}")
    print()

    for scene_name in args.scenes:
        scene_dir = args.test_dir / scene_name
        if not scene_dir.exists():
            print(f"  [warn] Scene not found, skipping: {scene_dir}")
            continue

        bag_name    = f"test_rosbag_{scene_name}"
        out_bag_dir = out_root / bag_name

        if out_bag_dir.exists():
            import shutil
            print(f"  [overwrite] Removing existing bag: {out_bag_dir}")
            shutil.rmtree(out_bag_dir)

        convert_scene(scene_dir, out_bag_dir, args.fps)

    print("=" * 60)
    print("All done.")
    print()
    print("Replay example:")
    print(f"  source /opt/ros/humble/setup.bash")
    print(f"  ros2 bag play {out_root}/test_rosbag_000001 --loop")


if __name__ == "__main__":
    main()
