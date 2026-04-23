#!/usr/bin/env python3
"""
Live webcam ping pong ball tracker using the BlurBall/WASB model.

Usage:
    python live_track.py --model_path checkpoint_ep27_repacked.pth
    python live_track.py --model_path checkpoint_ep27_repacked.pth --camera 0 --threshold 0.5

Controls:
    q / ESC  - quit
    t        - cycle score threshold (0.3 / 0.5 / 0.7)
    h        - toggle heatmap overlay
"""

import argparse
import sys
import os
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T

# Import BlurBall model directly (avoid triggering utils/__init__.py which needs skimage)
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "models.blurball",
    os.path.join(os.path.dirname(__file__), "src", "models", "blurball.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
BlurBall = _mod.BlurBall


# ── Inlined affine helpers (from src/utils/image.py) ───────────────────────
def _get_3rd_point(a, b):
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)

def _get_dir(src_point, rot_rad):
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    return [src_point[0] * cs - src_point[1] * sn,
            src_point[0] * sn + src_point[1] * cs]

def get_affine_transform(center, scale, rot, output_size,
                         shift=np.array([0, 0], dtype=np.float32), inv=0):
    if not isinstance(scale, np.ndarray) and not isinstance(scale, list):
        scale = np.array([scale, scale], dtype=np.float32)
    scale_tmp = scale
    src_w = scale_tmp[0]
    dst_w, dst_h = output_size[0], output_size[1]
    rot_rad = np.pi * rot / 180
    src_dir = _get_dir([0, src_w * -0.5], rot_rad)
    dst_dir = np.array([0, dst_w * -0.5], np.float32)
    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center + scale_tmp * shift
    src[1, :] = center + src_dir + scale_tmp * shift
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5], np.float32) + dst_dir
    src[2:, :] = _get_3rd_point(src[0, :], src[1, :])
    dst[2:, :] = _get_3rd_point(dst[0, :], dst[1, :])
    if inv:
        trans = cv2.getAffineTransform(np.float32(dst), np.float32(src))
    else:
        trans = cv2.getAffineTransform(np.float32(src), np.float32(dst))
    return trans

def affine_transform(pt, t):
    new_pt = np.array([pt[0], pt[1], 1.0], dtype=np.float32).T
    new_pt = np.dot(t, new_pt)
    return new_pt[:2]


class AttrDict(dict):
    """Dict that supports both d['key'] and d.key access (recursive)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict) and not isinstance(value, AttrDict):
                self[key] = AttrDict(value)
            elif isinstance(value, list):
                self[key] = [AttrDict(v) if isinstance(v, dict) else v for v in value]

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'AttrDict' has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value


# ── Model config matching blurball.yaml / wasb.yaml ────────────────────────
MODEL_CFG = AttrDict({
    "name": "blurball",
    "frames_in": 3,
    "frames_out": 3,
    "inp_height": 288,
    "inp_width": 512,
    "out_height": 288,
    "out_width": 512,
    "rgb_diff": False,
    "out_scales": [0],
    "MODEL": {
        "EXTRA": {
            "FINAL_CONV_KERNEL": 1,
            "PRETRAINED_LAYERS": ["*"],
            "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
            "STAGE1": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 1,
                "BLOCK": "BOTTLENECK",
                "NUM_BLOCKS": [1],
                "NUM_CHANNELS": [32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE2": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 2,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2],
                "NUM_CHANNELS": [16, 32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE3": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 3,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64],
                "FUSE_METHOD": "SUM",
            },
            "STAGE4": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 4,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64, 128],
                "FUSE_METHOD": "SUM",
            },
            "DECONV": {
                "NUM_DECONVS": 0,
                "KERNEL_SIZE": [],
                "NUM_BASIC_BLOCKS": 2,
            },
        },
        "INIT_WEIGHTS": True,
    },
})


def load_model(model_path, device="cuda"):
    """Build the BlurBall model and load checkpoint weights."""
    model = BlurBall(MODEL_CFG)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"✓ Model loaded from {model_path} (epoch {checkpoint.get('epoch', '?')})")
    print(f"  F1={checkpoint.get('video_inference_f1', 0):.3f}  "
          f"Prec={checkpoint.get('video_inference_prec', 0):.3f}  "
          f"Recall={checkpoint.get('video_inference_recall', 0):.3f}")
    return model


def detect_ball(heatmap, score_threshold, affine_mat):
    """
    Connected-components postprocessor.
    Returns list of dicts with center, bbox corners, and score in original frame coords.
    """
    detections = []
    if np.max(heatmap) <= score_threshold:
        return detections

    _, hm_bin = cv2.threshold(heatmap, score_threshold, 1, cv2.THRESH_BINARY)
    n_labels, labels = cv2.connectedComponents(hm_bin.astype(np.uint8))

    for m in range(1, n_labels):
        ys, xs = np.where(labels == m)
        ws = heatmap[ys, xs]
        score = float(ws.sum())
        # Weighted center
        cx = float(np.sum(xs * ws) / np.sum(ws))
        cy = float(np.sum(ys * ws) / np.sum(ws))
        # Bounding box in heatmap coords (with a small padding)
        pad = 2
        x_min, x_max = float(xs.min()) - pad, float(xs.max()) + pad
        y_min, y_max = float(ys.min()) - pad, float(ys.max()) + pad
        # Transform to original image coordinates
        center_orig = affine_transform(np.array([cx, cy]), affine_mat)
        tl_orig = affine_transform(np.array([x_min, y_min]), affine_mat)
        br_orig = affine_transform(np.array([x_max, y_max]), affine_mat)
        detections.append({
            "cx": center_orig[0], "cy": center_orig[1],
            "x1": tl_orig[0], "y1": tl_orig[1],
            "x2": br_orig[0], "y2": br_orig[1],
            "score": score,
        })

    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections


def main():
    parser = argparse.ArgumentParser(description="Live ping pong ball tracker")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to checkpoint (e.g. checkpoint_ep27_repacked.pth)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Detection score threshold (default: 0.5)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda or cpu")
    parser.add_argument("--width", type=int, default=None,
                        help="Camera capture width (default: camera native)")
    parser.add_argument("--height", type=int, default=None,
                        help="Camera capture height (default: camera native)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Save output video to MP4 file (e.g. --output tracking.mp4)")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("⚠ CUDA not available, falling back to CPU (will be slow)")
        device = "cpu"

    # ── Load model ─────────────────────────────────────────────────────
    model = load_model(args.model_path, device)

    # ── Open camera ────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"✗ Cannot open camera {args.camera}")
        sys.exit(1)

    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"✓ Camera {args.camera} opened: {w}×{h}")

    # ── Video writer (optional) ────────────────────────────────────────
    video_writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cam_fps = cap.get(cv2.CAP_PROP_FPS)
        out_fps = cam_fps if cam_fps > 0 else 25.0
        video_writer = cv2.VideoWriter(args.output, fourcc, out_fps, (w, h))
        if video_writer.isOpened():
            print(f"✓ Recording to {args.output} ({out_fps:.0f} fps)")
        else:
            print(f"✗ Failed to open video writer for {args.output}")
            video_writer = None

    # ── Preprocessing ──────────────────────────────────────────────────
    inp_w, inp_h = MODEL_CFG["inp_width"], MODEL_CFG["inp_height"]
    c = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    s = max(h, w) * 1.0

    # Inverse affine transform (heatmap coords → original image coords)
    inv_affine = get_affine_transform(c, s, 0, [inp_w, inp_h], inv=1)

    preprocess = T.Compose([
        T.ToPILImage(),
        T.Resize((inp_h, inp_w)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # ── State ──────────────────────────────────────────────────────────
    frame_buffer = deque(maxlen=3)  # sliding window of 3 frames
    trail = deque(maxlen=60)        # ball position trail for visualization
    score_threshold = args.threshold
    thresholds = [0.3, 0.5, 0.7]
    show_heatmap = False
    fps_history = deque(maxlen=30)

    print(f"\n🏓 Live tracking started! (threshold={score_threshold})")
    print("   [q/ESC] quit  [t] cycle threshold  [h] toggle heatmap\n")

    with torch.no_grad():
        while True:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                print("✗ Failed to read frame")
                break

            # Convert BGR → RGB for preprocessing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = preprocess(frame_rgb)
            frame_buffer.append(frame_tensor)

            display = frame.copy()
            ball_detected = False
            ball_x, ball_y = 0, 0

            # Need 3 frames to run inference
            if len(frame_buffer) == 3:
                # Stack 3 frames → [1, 9, H, W]
                input_tensor = torch.cat(list(frame_buffer), dim=0).unsqueeze(0).to(device)

                # Run model
                preds = model(input_tensor)

                # Get heatmap for the middle frame (index 1)
                hm = preds[0][0, 1].sigmoid().cpu().numpy()  # [H, W]

                # Detect ball position
                detections = detect_ball(hm, score_threshold, inv_affine)

                if detections:
                    det = detections[0]  # best detection
                    ball_x = int(max(0, min(det["cx"], w - 1)))
                    ball_y = int(max(0, min(det["cy"], h - 1)))
                    x1 = int(max(0, min(det["x1"], w - 1)))
                    y1 = int(max(0, min(det["y1"], h - 1)))
                    x2 = int(max(0, min(det["x2"], w - 1)))
                    y2 = int(max(0, min(det["y2"], h - 1)))
                    score = det["score"]
                    ball_detected = True
                    trail.append((ball_x, ball_y, score))

                    # Draw bounding box
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    # Center dot
                    cv2.circle(display, (ball_x, ball_y), 3, (0, 255, 0), -1)

                    # Score label above the box
                    label = f"ball {score:.1f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(display, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 255, 0), -1)
                    cv2.putText(display, label, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                                cv2.LINE_AA)

                # Draw trail
                for i, (tx, ty, ts) in enumerate(trail):
                    alpha = (i + 1) / len(trail)
                    color = (0, int(255 * alpha), int(100 * (1 - alpha)))
                    radius = max(1, int(3 * alpha))
                    cv2.circle(display, (tx, ty), radius, color, -1)

                # Heatmap overlay
                if show_heatmap:
                    hm_resized = cv2.resize(hm, (w, h))
                    hm_color = cv2.applyColorMap(
                        (hm_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
                    )
                    display = cv2.addWeighted(display, 0.6, hm_color, 0.4, 0)

            # ── HUD ───────────────────────────────────────────────────
            dt = time.time() - t0
            fps = 1.0 / max(dt, 1e-6)
            fps_history.append(fps)
            avg_fps = np.mean(fps_history)

            # Status bar background
            cv2.rectangle(display, (0, 0), (w, 38), (0, 0, 0), -1)

            # FPS
            fps_color = (0, 255, 0) if avg_fps > 20 else (0, 200, 255) if avg_fps > 10 else (0, 0, 255)
            cv2.putText(display, f"FPS: {avg_fps:.0f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, fps_color, 2, cv2.LINE_AA)

            # Threshold
            cv2.putText(display, f"Thr: {score_threshold:.1f}", (140, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA)

            # Buffer status
            buf_text = f"Buf: {len(frame_buffer)}/3"
            cv2.putText(display, buf_text, (280, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA)

            # Detection status
            if ball_detected:
                cv2.putText(display, f"BALL ({ball_x},{ball_y})", (420, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
            else:
                cv2.putText(display, "NO BALL", (420, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

            # Heatmap indicator
            if show_heatmap:
                cv2.putText(display, "HM", (w - 50, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2, cv2.LINE_AA)

            # Write frame to video file
            if video_writer is not None:
                video_writer.write(display)

            cv2.imshow("Ping Pong Ball Tracker", display)

            # ── Key handling ──────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            elif key == ord("t"):
                idx = thresholds.index(score_threshold) if score_threshold in thresholds else 0
                score_threshold = thresholds[(idx + 1) % len(thresholds)]
                print(f"  → Threshold changed to {score_threshold}")
            elif key == ord("h"):
                show_heatmap = not show_heatmap
                print(f"  → Heatmap {'ON' if show_heatmap else 'OFF'}")

    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"✓ Video saved to {args.output}")
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
