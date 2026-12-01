import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ga3ce.models.ga3ce_model import GA3CEModel
from ga3ce.models.robust_view_estimator import Robust3DViewEstimator
from preprocessing.pose.head_crop import get_head_box_from_keypoints, crop_head_image
from preprocessing.pose.pose_normalization import (
    compute_cyclotorsion_rotation,
    compute_t_pose,
)

INPUTS_PATH = ROOT / "data" / "intermediate" / "single_frame_inputs.npz"
POSE_RAW_PATH = ROOT / "data" / "intermediate" / "metrabs_output.npz"
IMAGE_PATH = ROOT / "metrabs" / "img" / "test_image_3dpw.jpg"
OUTPUT_PATH = ROOT / "data" / "intermediate" / "single_frame_predictions.npz"


def main():
    if not INPUTS_PATH.is_file():
        raise FileNotFoundError(f"Missing input perception data: {INPUTS_PATH}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Missing test image: {IMAGE_PATH}")

    # 1. Load perception inputs
    with np.load(INPUTS_PATH) as data:
        normalized_poses = data["normalized_poses"]         # (2, 15, 3)
        poses2d = data["poses2d"]                           # (2, 30, 2)
        t_poses = data["t_poses"]                           # (2, 3)
        positions_3d_rel = data["positions_3d_relative"]   # (2, 70, 3)

    with np.load(POSE_RAW_PATH) as pdata:
        poses3d_raw = pdata["poses3d"]                      # (2, 30, 3)

    raw_img = Image.open(IMAGE_PATH).convert("RGB")
    img_w, img_h = raw_img.size

    num_subjects = len(normalized_poses)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("================ GA3CE INFERENCE: SINGLE FRAME ================")
    print(f"Device: {device}")
    print(f"Number of subjects detected: {num_subjects}")
    print(f"Number of 3D object context regions: {positions_3d_rel.shape[1]}")

    # 2. Extract Head Crops & Compute Anatomical 3D View Prior (f_view)
    print("\n[Stage 1] Estimating 3D View Direction Prior (f_view)...")
    estimator = Robust3DViewEstimator()
    v_cam = estimator.estimate_from_keypoints_3d(poses3d_raw).to(device)
    v_cam_np = v_cam.cpu().numpy()

    head_boxes = []
    for j in range(num_subjects):
        box = get_head_box_from_keypoints(poses2d[j], (img_h, img_w))
        head_boxes.append(box)
        print(f"  Subject {j+1}: Head Bounding Box = {box}")
        print(f"  Subject {j+1}: Anatomical 3D View Prior v = [{v_cam_np[j,0]:+.4f}, {v_cam_np[j,1]:+.4f}, {v_cam_np[j,2]:+.4f}]")

    # 3. Compute Cyclotorsion Rotations (R_cyclo)
    R_cyclo_list = []
    for j in range(num_subjects):
        R_cyclo_list.append(compute_cyclotorsion_rotation(t_poses[j]))
    R_cyclo_arr = np.asarray(R_cyclo_list, dtype=np.float32)

    # 4. GA3CE Transformer Forward Pass
    print("\n[Stage 2] Running GA3CE Context Transformer...")
    t_poses_norm = torch.from_numpy(normalized_poses).float().to(device)
    t_pos_rel = torch.from_numpy(positions_3d_rel).float().to(device)
    t_R_cyclo = torch.from_numpy(R_cyclo_arr).float().to(device)

    model = GA3CEModel().to(device)
    model.eval()

    with torch.no_grad():
        outputs = model(
            positions_3d_relative=t_pos_rel,
            normalized_poses=t_poses_norm,
            R_cyclo=t_R_cyclo,
            view_directions=v_cam,
        )

    gaze_3d = outputs["gaze_3d"].cpu().numpy()
    residual_gaze = outputs["residual_gaze"].cpu().numpy()
    attention_bias = outputs["attention_bias"].cpu().numpy()

    print("\n================ FINAL PREDICTED 3D GAZE ================")
    for j in range(num_subjects):
        vec = gaze_3d[j]
        norm = np.linalg.norm(vec)
        print(f"\nSubject {j + 1}:")
        print(f"  Head position (cam): {t_poses[j]}")
        print(f"  Initial View Prior (v): [{v_cam_np[j,0]:+.4f}, {v_cam_np[j,1]:+.4f}, {v_cam_np[j,2]:+.4f}]")
        print(f"  Refined 3D Gaze Vector (g): [{vec[0]:+.4f}, {vec[1]:+.4f}, {vec[2]:+.4f}]")
        print(f"  Gaze Vector Norm: {norm:.5f}")
        print(f"  Residual Gaze Correction (g'): [{residual_gaze[j, 0]:+.4f}, {residual_gaze[j, 1]:+.4f}, {residual_gaze[j, 2]:+.4f}]")
        print(f"  Top Attended 3D Object Bias: {np.max(attention_bias[j]):.4f}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        gaze_3d=gaze_3d,
        residual_gaze=residual_gaze,
        view_prior=v_cam_np,
        attention_bias=attention_bias,
        t_poses=t_poses,
        head_boxes=np.array(head_boxes),
    )
    print(f"\nSaved refined predictions to: {OUTPUT_PATH}")
    print("GA3CE FULL INFERENCE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
