import time
import sys
from pathlib import Path
import cv2
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ga3ce.models.ga3ce_model import GA3CEModel
from ga3ce.tracking.hybrid_tracker import HybridFarCloseTracker
from ga3ce.tracking.temporal_filter import TemporalGazeFilter
from ga3ce.visualization.gaze_renderer import draw_gaze_overlay
from preprocessing.pose.pose_normalization import compute_cyclotorsion_rotation


def build_live_scene_context_anchors(
    head_pos_3d: np.ndarray,
    num_objects: int = 70,
) -> np.ndarray:
    thetas = np.linspace(-np.pi / 2, np.pi / 2, 10)
    phis = np.linspace(-np.pi / 3, np.pi / 3, 7)

    anchors = []
    for t in thetas:
        for p in phis:
            dist = 1000.0 + 500.0 * np.cos(t)
            x = dist * np.sin(t)
            y = dist * np.sin(p)
            z = dist * np.cos(t) * np.cos(p)
            anchors.append([x, y, z])

    anchors = np.array(anchors, dtype=np.float32)[:num_objects]
    return anchors


def main():
    print("=" * 65)
    print("GA3CE PRECISION 3D GAZE TRACKER")
    print("Features: Eyeball Iris Glance + Far Distance + Live Distance Badge")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Inference Device: {device}")

    # 1. Initialize GA3CE Model
    print("Loading GA3CE Context Transformer...")
    model = GA3CEModel().to(device)
    model.eval()

    # 2. Initialize Hybrid Far/Close Tracker with Iris & Long-Range Support
    print("Initializing Hybrid Far/Close 3D Tracker (Close Iris + Far Body Pose)...")
    tracker = HybridFarCloseTracker(max_num_people=4)

    # 3. Anti-Jitter Smoother
    gaze_smoother = TemporalGazeFilter(alpha=0.35)

    # 4. Open Webcam
    print("\nOpening Camera Feed...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Fatal Error: No webcam detected!")
            return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Webcam running at: {actual_w} x {actual_h}")
    print("\n>>> PRESS 'q' IN THE WEBCAM WINDOW TO EXIT <<<\n")

    f = float(max(actual_w, actual_h))
    K = np.array([
        [f, 0.0, actual_w / 2.0],
        [0.0, f, actual_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    colors = [
        (0, 255, 0),    # Lime Green (Person 1)
        (255, 255, 0),  # Cyan (Person 2)
        (0, 165, 255),  # Orange (Person 3)
        (255, 0, 255),  # Magenta (Person 4)
    ]

    fps_counter = 0
    start_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror for natural mirror view
        frame = cv2.flip(frame, 1)

        # 1. Track all faces + eyeball irises + distances
        subjects = tracker.process_frame(frame, K)
        num_detected = len(subjects)

        for idx, subj in enumerate(subjects):
            head_pos_3d = subj["head_pos_3d"]
            face_forward = subj["face_forward_3d"]
            norm_pose = subj["normalized_pose_15"]
            head_box = subj["head_box"]
            dist_m = subj["distance_m"]

            # Cyclotorsion rotation
            R_cyclo = compute_cyclotorsion_rotation(head_pos_3d)

            # 3D anchors
            rel_anchors = build_live_scene_context_anchors(head_pos_3d, num_objects=70)

            # PyTorch Batch
            t_norm_poses = torch.from_numpy(norm_pose).unsqueeze(0).float().to(device)
            t_rel_pos = torch.from_numpy(rel_anchors).unsqueeze(0).float().to(device)
            t_R_cyclo = torch.from_numpy(R_cyclo).unsqueeze(0).float().to(device)
            t_view = torch.from_numpy(face_forward).unsqueeze(0).float().to(device)

            with torch.no_grad():
                out = model(
                    positions_3d_relative=t_rel_pos,
                    normalized_poses=t_norm_poses,
                    R_cyclo=t_R_cyclo,
                    view_directions=t_view,
                )

            raw_gaze = out["gaze_3d"][0].cpu().numpy()
            smoothed_gaze = gaze_smoother.filter(idx, raw_gaze)

            col = colors[idx % len(colors)]
            frame = draw_gaze_overlay(
                image=frame,
                subject_idx=idx + 1,
                head_box=head_box,
                head_pos_3d=head_pos_3d,
                gaze_dir_3d=smoothed_gaze,
                intrinsics=K,
                distance_m=dist_m,
                color=col,
            )

        # FPS calculation
        fps_counter += 1
        if time.time() - start_time >= 1.0:
            fps = fps_counter / (time.time() - start_time)
            fps_counter = 0
            start_time = time.time()

        # Header HUD
        cv2.rectangle(frame, (0, 0), (actual_w, 45), (20, 20, 20), -1)
        header = f"GA3CE Precision Gaze | People: {num_detected} | FPS: {fps:.1f} | Device: {device.upper()}"
        cv2.putText(
            frame,
            header,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 200),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("GA3CE Live 3D Gaze (Iris + Distance Badge) - Press 'q' to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Exiting live demo...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Demo closed cleanly.")


if __name__ == "__main__":
    main()
