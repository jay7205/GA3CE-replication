import sys
from pathlib import Path
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INPUTS_PATH = ROOT / "data" / "intermediate" / "single_frame_inputs.npz"
OUTPUT_PATH = ROOT / "data" / "intermediate" / "prepared_features.npz"

from ga3ce.features.feature_builder import GA3CEFeatureBuilder


def main():
    if not INPUTS_PATH.is_file():
        raise FileNotFoundError(f"Missing inputs file: {INPUTS_PATH}")

    with np.load(INPUTS_PATH) as data:
        normalized_poses = torch.from_numpy(data["normalized_poses"])       # (2, 15, 3)
        positions_3d_rel = torch.from_numpy(data["positions_3d_relative"]) # (2, 70, 3)

    builder = GA3CEFeatureBuilder()
    builder.eval()

    with torch.no_grad():
        object_features, subject_features, view_directions = builder(
            positions_3d_relative=positions_3d_rel,
            normalized_poses=normalized_poses,
        )

    print("================ GA3CE FEATURE PREPARATION ================")
    print(f"Number of subjects: {len(normalized_poses)}")
    print(f"Object features shape: {object_features.shape} (Expected: B, N_obj, 256)")
    print(f"Subject features shape: {subject_features.shape} (Expected: B, 1, 256)")
    print(f"View directions shape: {view_directions.shape} (Expected: B, 3)")

    assert object_features.shape == (2, 70, 256)
    assert subject_features.shape == (2, 1, 256)
    assert view_directions.shape == (2, 3)
    assert torch.isfinite(object_features).all()
    assert torch.isfinite(subject_features).all()
    assert torch.isfinite(view_directions).all()

    np.savez_compressed(
        OUTPUT_PATH,
        object_features=object_features.cpu().numpy(),
        subject_features=subject_features.cpu().numpy(),
        view_directions=view_directions.cpu().numpy(),
        positions_3d_relative=positions_3d_rel.cpu().numpy(),
    )

    print(f"Successfully saved prepared features to {OUTPUT_PATH}")
    print("ALL FEATURE CHECKS PASSED.")


if __name__ == "__main__":
    main()

