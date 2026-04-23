#!/usr/bin/env python3
import argparse
import sys
import time
from collections import deque
import cv2
import numpy as np

from tracker_engine import TrackerEngine
from auto_recorder import AutoRecorder

def main():
    parser = argparse.ArgumentParser(description="Live ping pong auto-tracker & highlight recorder")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    engine = TrackerEngine(args.model_path, args.device, args.threshold)
    
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"✗ Cannot open camera {args.camera}")
        sys.exit(1)
        
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = cam_fps if cam_fps > 0 else 30.0
    print(f"✓ Camera {args.camera} opened: {w}×{h} @ {fps}fps")

    recorder = AutoRecorder(fps=fps, resolution=(w, h))

    trail = deque(maxlen=60)
    fps_history = deque(maxlen=30)
    show_heatmap = False

    print("\n🏓 Live Tracking & Auto-Highlight Active!")
    print("   [q/ESC] quit  [t] cycle threshold  [h] toggle heatmap\n")

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Run Tracker
        res, hm = engine.process_frame(frame)
        
        display = frame.copy()
        
        # 2. Render Ball and Trail
        if res["visi"]:
            bx, by = int(res["x"]), int(res["y"])
            score = res["score"]
            trail.append((bx, by))
            
            # Draw bbox if we mapped it back
            if res["bbox"]:
                x1, y1, x2, y2 = map(int, res["bbox"])
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            cv2.circle(display, (bx, by), 4, (0, 255, 0), -1)
            
            label = f"{score:.1f}"
            cv2.putText(display, label, (bx + 15, by - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        
        # Draw trail
        for i, (tx, ty) in enumerate(trail):
            alpha = (i + 1) / len(trail)
            color = (0, int(255 * alpha), int(100 * (1 - alpha)))
            radius = max(1, int(3 * alpha))
            cv2.circle(display, (tx, ty), radius, color, -1)

        if show_heatmap and hm is not None:
            hm_resized = cv2.resize(hm, (w, h))
            hm_color = cv2.applyColorMap((hm_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
            display = cv2.addWeighted(display, 0.6, hm_color, 0.4, 0)
            
        # 3. Handle Auto-recording
        # We pass the tracking dict directly
        is_recording = recorder.update(display, res)

        # 4. HUD
        dt = time.time() - t0
        avg_fps = np.mean(fps_history) if len(fps_history) > 0 else 0
        fps_history.append(1.0 / max(dt, 1e-6))
        
        cv2.rectangle(display, (0, 0), (w, 38), (0, 0, 0), -1)
        
        # FPS & Threshold
        cv2.putText(display, f"FPS: {avg_fps:.0f}  Thr: {engine.threshold:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if avg_fps>20 else (0,0,255), 2)
                    
        # State
        if is_recording:
            cv2.circle(display, (w - 40, 20), 8, (0, 0, 255), -1)
            cv2.putText(display, "REC", (w - 100, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        elif res['visi']:
            cv2.putText(display, "TRACKING", (w - 120, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        else:
            cv2.putText(display, "WAITING...", (w - 130, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

        cv2.imshow("Ping Pong Auto-Tracker", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("t"):
            thresholds = [0.3, 0.5, 0.7]
            idx = thresholds.index(engine.threshold) if engine.threshold in thresholds else 0
            engine.threshold = thresholds[(idx + 1) % len(thresholds)]
        elif key == ord("h"):
            show_heatmap = not show_heatmap

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()
