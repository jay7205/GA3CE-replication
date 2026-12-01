import sys
from pathlib import Path
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ga3ce.models.ga3ce_model import GA3CEModel


def test_full_forward_pipeline():
    torch.manual_seed(42)

    batch_size = 2
    num_objects = 70

    # Random test tensors
    positions_3d_rel = torch.randn(batch_size, num_objects, 3, requires_grad=True)
    normalized_poses = torch.randn(batch_size, 15, 3, requires_grad=True)

    # Random valid orthogonal rotation matrices for R_cyclo
    # Generate via QR decomposition
    random_matrices = torch.randn(batch_size, 3, 3)
    q, _ = torch.linalg.qr(random_matrices)
    R_cyclo = q

    view_directions = torch.randn(batch_size, 3, requires_grad=True)

    model = GA3CEModel()
    model.eval()

    # 1. Test forward pass
    with torch.no_grad():
        outputs = model(
            positions_3d_relative=positions_3d_rel,
            normalized_poses=normalized_poses,
            R_cyclo=R_cyclo,
            view_directions=view_directions,
        )

    gaze_3d = outputs["gaze_3d"]
    residual_gaze = outputs["residual_gaze"]
    attention_bias = outputs["attention_bias"]

    # Validations
    assert gaze_3d.shape == (batch_size, 3), f"gaze_3d shape mismatch: {gaze_3d.shape}"
    assert residual_gaze.shape == (batch_size, 3), f"residual_gaze shape mismatch: {residual_gaze.shape}"
    assert attention_bias.shape == (batch_size, num_objects), f"attention_bias shape mismatch: {attention_bias.shape}"

    # Verify unit length normalization of 3D gaze
    norms = torch.linalg.vector_norm(gaze_3d, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), f"gaze_3d is not unit vector: {norms}"
    assert torch.isfinite(gaze_3d).all(), "gaze_3d contains non-finite values"

    # 2. Test backward pass and gradient flow
    model.train()
    outputs_train = model(
        positions_3d_relative=positions_3d_rel,
        normalized_poses=normalized_poses,
        R_cyclo=R_cyclo,
        view_directions=view_directions,
    )
    loss = outputs_train["gaze_3d"].sum()
    loss.backward()

    assert positions_3d_rel.grad is not None, "Gradient did not flow to object positions"
    assert normalized_poses.grad is not None, "Gradient did not flow to pose keypoints"
    assert view_directions.grad is not None, "Gradient did not flow to view directions"

    print("ALL FULL PIPELINE TESTS PASSED.")


if __name__ == "__main__":
    test_full_forward_pipeline()
