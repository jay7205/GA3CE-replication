import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ga3ce.visualization.gaze_renderer import draw_gaze_overlay
from scripts.build_3d_context import get_default_intrinsics

PRED_PATH = ROOT / "data" / "intermediate" / "single_frame_predictions.npz"
IMAGE_PATH = ROOT / "metrabs" / "img" / "test_image_3dpw.jpg"
OUTPUT_IMG_PATH = ROOT / "outputs" / "gaze_prediction_visualization.jpg"


def main():
    if not PRED_PATH.is_file():
        raise FileNotFoundError(f"Predictions not found: {PRED_PATH}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Test image not found: {IMAGE_PATH}")

    # 1. Load image and predictions
    image = cv2.imread(str(IMAGE_PATH))
    h, w, _ = image.shape
    intrinsics = get_default_intrinsics(h, w)

    with np.load(PRED_PATH) as data:
        gaze_3d = data["gaze_3d"]            # (2, 3)
        t_poses = data["t_poses"]            # (2, 3)
        head_boxes = data["head_boxes"]      # (2, 4)
        view_prior = data.get("view_prior", None)

    num_subjects = len(gaze_3d)
    print("================ VISUALIZING GA3CE 3D GAZE ================")
    print(f"Image Resolution: {w} x {h}")
    print(f"Number of subjects to render: {num_subjects}")

    # Color palette (BGR): Lime Green for subject 1, Cyan for subject 2
    colors = [(0, 255, 0), (255, 255, 0)]

    for j in range(num_subjects):
        col = colors[j % len(colors)]
        image = draw_gaze_overlay(
            image=image,
            subject_idx=j + 1,
            head_box=tuple(head_boxes[j]),
            head_pos_3d=t_poses[j],
            gaze_dir_3d=gaze_3d[j],
            intrinsics=intrinsics,
            color=col,
        )
        print(f"Rendered Subject {j+1}:")
        print(f"  Head 3D: {t_poses[j]}")
        print(f"  Gaze 3D Vector: [{gaze_3d[j,0]:+.3f}, {gaze_3d[j,1]:+.3f}, {gaze_3d[j,2]:+.3f}]")

    # Add HUD title bar
    cv2.rectangle(image, (0, 0), (w, 60), (30, 30, 30), -1)
    title = "GA3CE: 3D Gaze Estimation (CVPR 2025 Replication)"
    cv2.putText(
        image,
        title,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 255, 200),
        2,
        cv2.LINE_AA,
    )

    OUTPUT_IMG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_IMG_PATH), image)

    print(f"\nSuccessfully saved visualization to: {OUTPUT_IMG_PATH}")
    print("VISUALIZATION COMPLETE.")


if __name__ == "__main__":
    main()
