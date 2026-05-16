#!/usr/bin/env python3
"""
Test inference: run the YOLO segmentation ONNX model on a TUDL (TUD-L) scene
and produce colour-overlayed output images.

Each of the 3 TUDL classes gets a distinct colour overlay:
  dragon                ->  blue   (BGR 220, 60,   0)
  frog                  ->  yellow (BGR   0, 210, 255)
  watering-can          ->  green  (BGR   0, 200,  60)

Usage
-----
  # Run on scene 000000 (default), save results to runs/infer/scene_000000/:
  python training/infer_scene.py

  # Run on a specific scene:
  python training/infer_scene.py --scene 000005

  # Run on BOP19 test scene:
  python training/infer_scene.py --scene 000048 --scene-dir data/raw/extracted/test

  # Control output:
  python training/infer_scene.py --scene 000000 --max-frames 50 --conf 0.3

  # Write a video instead of individual frames:
  python training/infer_scene.py --scene 000000 --video
"""

import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.resolve()

DEFAULT_MODEL    = REPO_ROOT / "models" / "yolo_detector.onnx"
DEFAULT_SCENE_DIR = REPO_ROOT / "data" / "train_real_prepared"
DEFAULT_OUT_DIR  = REPO_ROOT / "runs" / "infer"

# TUDL object names (must match training class order)
CLASS_NAMES = ["dragon", "frog", "watering_can"]

# BGR colours per class -- visually distinct on dark and light backgrounds
CLASS_COLORS = [
    (220,  60,   0),   # dragon      -> blue
    (  0, 210, 255),   # frog        -> yellow
    (  0, 200,  60),   # watering_can-> green
]

# Segmentation mask overlay opacity [0-1]
MASK_ALPHA = 0.45

# Input size the model was trained on
MODEL_IMGSZ = 640

# YOLO11 output layout (no separate objectness score):
#   output0: [1, 4+nc+nm, 8400]  → boxes + class scores + mask coeffs
#   output1: [1, nm, 160, 160]   → prototype masks
# With nc=3, nm=32 → dim-1 = 39
NC = 3          # number of classes
NM = 32         # number of mask prototypes (read from output1 at runtime)


# ---------------------------------------------------------------------------
# Pre/post processing
# ---------------------------------------------------------------------------

def letterbox(
    img: np.ndarray,
    new_size: int = MODEL_IMGSZ,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize image to (new_size x new_size) with grey padding, preserving aspect ratio.

    Returns
    -------
    img_lb   : padded image (new_size, new_size, 3)
    scale    : resize scale factor
    (pad_w, pad_h) : padding applied (half each side)
    """
    h, w = img.shape[:2]
    scale = min(new_size / h, new_size / w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))

    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_h = (new_size - new_h) / 2
    pad_w = (new_size - new_w) / 2
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right  = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    img_lb = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return img_lb, scale, (left, top)


def preprocess(img_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """BGR → normalised CHW float32 tensor for ONNX Runtime."""
    img_lb, scale, pad = letterbox(img_bgr)
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    tensor = img_rgb.astype(np.float32) / 255.0          # [0, 1]
    tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis]  # (1, 3, H, W)
    return tensor, scale, pad


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert cx,cy,w,h → x1,y1,x2,y2."""
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    """Pure-numpy NMS. Returns indices to keep."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


def decode_output(
    output0: np.ndarray,   # (1, 4+1+nc+32, 8400)
    output1: np.ndarray,   # (1, 32, 160, 160)
    orig_h: int,
    orig_w: int,
    scale: float,
    pad: Tuple[int, int],
    conf_thr: float,
    iou_thr: float,
) -> List[dict]:
    """
    Decode YOLO-seg ONNX outputs into a list of detection dicts.

    Each dict has: class_id, score, box (x1,y1,x2,y2 in original image coords),
    mask (binary H×W in original image coords).
    """
    preds = output0[0].T          # (8400, 4+nc+nm)
    proto  = output1[0]            # (nm, 160, 160)
    nm = proto.shape[0]            # actual mask prototype count from model

    # Split columns — YOLO11 format: no objectness, just boxes + class scores + mask coeffs
    boxes_xywh   = preds[:, :4]              # cx,cy,w,h in letterbox space
    class_scores = preds[:, 4:4+NC]         # per-class confidence (already sigmoid-applied)
    mask_coeffs  = preds[:, 4+NC:]          # nm coefficients

    # Best class per anchor
    class_ids  = class_scores.argmax(axis=1)
    scores     = class_scores.max(axis=1)

    # Confidence filter
    mask_conf = scores > conf_thr
    if not mask_conf.any():
        return []

    boxes_xywh   = boxes_xywh[mask_conf]
    scores       = scores[mask_conf]
    class_ids    = class_ids[mask_conf]
    mask_coeffs  = mask_coeffs[mask_conf]

    # NMS per class
    boxes_xyxy = xywh2xyxy(boxes_xywh)
    all_keep = []
    for cls in range(NC):
        cls_mask = class_ids == cls
        if not cls_mask.any():
            continue
        idx = np.where(cls_mask)[0]
        keep = nms(boxes_xyxy[idx], scores[idx], iou_thr)
        all_keep.extend(idx[keep].tolist())

    if not all_keep:
        return []

    boxes_xyxy  = boxes_xyxy[all_keep]
    scores      = scores[all_keep]
    class_ids   = class_ids[all_keep]
    mask_coeffs = mask_coeffs[all_keep]

    pad_w, pad_h = pad
    proto_h, proto_w = proto.shape[1], proto.shape[2]

    results = []
    for i in range(len(all_keep)):
        # ---- Mask ----
        # Combine prototype masks using learned coefficients
        mask_logits = (mask_coeffs[i] @ proto.reshape(nm, -1)).reshape(proto_h, proto_w)
        mask_sigmoid = 1 / (1 + np.exp(-mask_logits))

        # Crop mask to the bounding box region in letterbox space (improves sharpness)
        b = boxes_xyxy[i]
        # Scale box from letterbox coords to proto coords
        pb = np.array([
            b[0] / MODEL_IMGSZ * proto_w,
            b[1] / MODEL_IMGSZ * proto_h,
            b[2] / MODEL_IMGSZ * proto_w,
            b[3] / MODEL_IMGSZ * proto_h,
        ]).clip(0)
        x1p, y1p, x2p, y2p = int(pb[0]), int(pb[1]), int(min(pb[2], proto_w)), int(min(pb[3], proto_h))
        mask_crop = np.zeros_like(mask_sigmoid)
        mask_crop[y1p:y2p, x1p:x2p] = mask_sigmoid[y1p:y2p, x1p:x2p]

        # Upsample to letterbox size, then remove padding → original image size
        mask_full = cv2.resize(mask_crop, (MODEL_IMGSZ, MODEL_IMGSZ), interpolation=cv2.INTER_LINEAR)
        mask_full = mask_full[pad_h: pad_h + int(orig_h * scale),
                              pad_w: pad_w + int(orig_w * scale)]
        mask_orig = cv2.resize(mask_full, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        binary_mask = (mask_orig > 0.5).astype(np.uint8)

        # ---- Box → original image coords ----
        box_orig = np.array([
            (b[0] - pad_w) / scale,
            (b[1] - pad_h) / scale,
            (b[2] - pad_w) / scale,
            (b[3] - pad_h) / scale,
        ]).clip(0)
        box_orig[[0, 2]] = box_orig[[0, 2]].clip(0, orig_w)
        box_orig[[1, 3]] = box_orig[[1, 3]].clip(0, orig_h)

        results.append({
            "class_id": int(class_ids[i]),
            "score":    float(scores[i]),
            "box":      box_orig.tolist(),
            "mask":     binary_mask,
        })

    return results


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_detections(img: np.ndarray, detections: List[dict]) -> np.ndarray:
    """Overlay coloured masks, bounding boxes, and class labels on the image."""
    overlay = img.copy()
    out = img.copy()

    for det in detections:
        cls_id = det["class_id"]
        score  = det["score"]
        box    = det["box"]
        mask   = det["mask"]
        color  = CLASS_COLORS[cls_id]
        name   = CLASS_NAMES[cls_id]

        # Filled mask overlay
        overlay[mask == 1] = color

        # Bounding box
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Label background + text
        label = f"{name}  {score:.2f}"
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness  = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.rectangle(out, (x1, y1 - th - baseline - 4), (x1 + tw + 4, y1), color, -1)
        text_color = (0, 0, 0) if sum(color) > 400 else (255, 255, 255)
        cv2.putText(out, label, (x1 + 2, y1 - baseline - 2),
                    font, font_scale, text_color, thickness, cv2.LINE_AA)

    # Blend mask overlay onto image
    cv2.addWeighted(overlay, MASK_ALPHA, out, 1 - MASK_ALPHA, 0, out)
    return out


def draw_legend(img: np.ndarray) -> np.ndarray:
    """Add a small colour legend to the top-right corner."""
    out = img.copy()
    h, w = out.shape[:2]
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness  = 1
    pad        = 8
    box_size   = 14
    line_h     = 22

    legend_w = 180
    legend_h = NC * line_h + pad * 2
    x0 = w - legend_w - pad
    y0 = pad

    cv2.rectangle(out, (x0, y0), (x0 + legend_w, y0 + legend_h), (30, 30, 30), -1)
    cv2.rectangle(out, (x0, y0), (x0 + legend_w, y0 + legend_h), (200, 200, 200), 1)

    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        bx = x0 + pad
        by = y0 + pad + i * line_h
        cv2.rectangle(out, (bx, by), (bx + box_size, by + box_size), color, -1)
        cv2.putText(out, name, (bx + box_size + 6, by + box_size - 2),
                    font, font_scale, (230, 230, 230), thickness, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model",     type=Path, default=DEFAULT_MODEL,
                   help=f"ONNX model path  (default: {DEFAULT_MODEL})")
    p.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE_DIR,
                   help=f"Root directory containing scene folders  (default: {DEFAULT_SCENE_DIR})")
    p.add_argument("--scene",     default="000000",
                   help="Scene folder name, e.g. 000000  (default: 000000)")
    p.add_argument("--out-dir",   type=Path, default=DEFAULT_OUT_DIR,
                   help=f"Output root directory  (default: {DEFAULT_OUT_DIR})")
    p.add_argument("--conf",      type=float, default=0.25,
                   help="Confidence threshold  (default: 0.25)")
    p.add_argument("--iou",       type=float, default=0.45,
                   help="NMS IoU threshold  (default: 0.45)")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Limit number of frames to process  (default: all)")
    p.add_argument("--stride",    type=int, default=1,
                   help="Process every N-th frame  (default: 1 = every frame)")
    p.add_argument("--video",     action="store_true",
                   help="Also write an MP4 video of the results.")
    p.add_argument("--video-fps", type=float, default=10.0,
                   help="FPS for output video  (default: 10)")
    p.add_argument("--no-save-frames", action="store_true",
                   help="Skip saving individual frame PNGs (use with --video to save only the video).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {args.model}\n"
            "Run training/export_onnx.py first."
        )

    scene_dir = args.scene_dir / args.scene
    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene directory not found: {scene_dir}")

    rgb_dir = scene_dir / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(f"No rgb/ subdirectory in {scene_dir}")

    # Collect frames
    exts = (".jpg", ".jpeg", ".png")
    frames = sorted(p for p in rgb_dir.iterdir() if p.suffix.lower() in exts)
    frames = frames[:: args.stride]
    if args.max_frames:
        frames = frames[: args.max_frames]

    if not frames:
        raise RuntimeError(f"No images found in {rgb_dir}")

    out_dir = args.out_dir / f"scene_{args.scene}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("YOLO Segmentation — Scene Inference")
    print("=" * 60)
    print(f"  Model      : {args.model}")
    print(f"  Scene      : {scene_dir}")
    print(f"  Frames     : {len(frames)}")
    print(f"  Conf / IoU : {args.conf} / {args.iou}")
    print(f"  Output     : {out_dir}")
    print()

    # Load ONNX model
    import onnxruntime as ort
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(args.model), sess_opts=sess_opts, providers=providers)
    provider_used = sess.get_providers()[0]
    print(f"  Provider   : {provider_used}")

    inp_name = sess.get_inputs()[0].name

    # Optional video writer (initialised on first frame)
    video_writer: Optional[cv2.VideoWriter] = None

    total_dets = 0
    frame_times = []

    for fi, frame_path in enumerate(frames):
        img_bgr = cv2.imread(str(frame_path))
        if img_bgr is None:
            print(f"  [warn] Could not read {frame_path}")
            continue

        orig_h, orig_w = img_bgr.shape[:2]

        # Preprocess
        tensor, scale, pad = preprocess(img_bgr)

        # Inference
        t0 = time.perf_counter()
        output0, output1 = sess.run(None, {inp_name: tensor})
        infer_ms = (time.perf_counter() - t0) * 1000
        frame_times.append(infer_ms)

        # Decode
        detections = decode_output(
            output0, output1,
            orig_h, orig_w, scale, pad,
            conf_thr=args.conf,
            iou_thr=args.iou,
        )
        total_dets += len(detections)

        # Draw
        vis = draw_detections(img_bgr, detections)
        vis = draw_legend(vis)

        # Frame counter overlay
        det_summary = ", ".join(
            f"{CLASS_NAMES[d['class_id']]}:{d['score']:.2f}" for d in detections
        ) or "no detections"
        cv2.putText(vis, f"frame {fi+1:04d}/{len(frames)}  |  {det_summary}",
                    (8, orig_h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (220, 220, 220), 1, cv2.LINE_AA)

        # Save frame
        if not args.no_save_frames:
            out_path = out_dir / f"{frame_path.stem}_pred.jpg"
            cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

        # Video
        if args.video:
            if video_writer is None:
                vpath = out_dir / "inference.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(
                    str(vpath), fourcc, args.video_fps, (orig_w, orig_h)
                )
            video_writer.write(vis)

        if (fi + 1) % 50 == 0 or (fi + 1) == len(frames):
            avg_ms = sum(frame_times[-50:]) / len(frame_times[-50:])
            print(f"  [{fi+1:>4}/{len(frames)}]  {avg_ms:5.1f} ms/frame  "
                  f"dets this frame: {len(detections)}")

    if video_writer is not None:
        video_writer.release()
        print(f"\n  Video saved : {out_dir / 'inference.mp4'}")

    avg_infer = sum(frame_times) / len(frame_times) if frame_times else 0
    print()
    print("=" * 60)
    print("Done.")
    print(f"  Frames processed : {len(frames)}")
    print(f"  Total detections : {total_dets}")
    print(f"  Avg infer time   : {avg_infer:.1f} ms/frame  ({1000/avg_infer:.1f} FPS)")
    print(f"  Output frames    : {out_dir}")
    if args.video:
        print(f"  Output video     : {out_dir / 'inference.mp4'}")


if __name__ == "__main__":
    main()
