import sys
from pathlib import Path
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ga3ce.features.feature_builder import GA3CEFeatureBuilder
from ga3ce.positional_encoding.exact_d3_encoding import (
    GA3CED3PositionalEncoding,
    ViewDirectionEncoding,
)

def test_feature_dimensions_and_gradients():
    batch_size = 2
    num_objects = 70

    # Synthetic inputs
    rel_positions = torch.randn(batch_size, num_objects, 3, requires_grad=True)
    norm_poses = torch.randn(batch_size, 15, 3, requires_grad=True)
    view_dirs = torch.randn(batch_size, 3, requires_grad=True)

    builder = GA3CEFeatureBuilder()

    obj_feat, subj_feat, view_out = builder(
        positions_3d_relative=rel_positions,
        normalized_poses=norm_poses,
        view_directions=view_dirs,
    )

    # 1. Shape validations
    assert obj_feat.shape == (batch_size, num_objects, 256), f"Obj feat shape mismatch: {obj_feat.shape}"
    assert subj_feat.shape == (batch_size, 1, 256), f"Subj feat shape mismatch: {subj_feat.shape}"
    assert view_out.shape == (batch_size, 3), f"View out shape mismatch: {view_out.shape}"

    # 2. Gradient flow check
    loss = obj_feat.sum() + subj_feat.sum()
    loss.backward()

    assert rel_positions.grad is not None, "Gradient did not flow to object positions"
    assert norm_poses.grad is not None, "Gradient did not flow to pose keypoints"
    assert view_dirs.grad is not None, "Gradient did not flow to view directions"

    print("ALL FEATURE TESTS PASSED.")

if __name__ == "__main__":
    test_feature_dimensions_and_gradients()

