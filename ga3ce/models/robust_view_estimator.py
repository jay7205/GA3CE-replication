import sys
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Joint taxonomy for MeTRAbs smpl+head_30:
# 24: nose, 25: left eye, 26: left ear, 27: right eye, 28: right ear, 29: head top


class Robust3DViewEstimator(nn.Module):
    """
    Robust 3D View Direction Estimator:
    Combines:
      1. Anatomical 3D head line-of-sight derived directly from MeTRAbs 3D skull keypoints
         (joints 24-29: nose, eyes, ears, head top) in camera metric coordinates.
      2. Ensures the vector points in standard camera coordinates (X right, Y down, Z forward).
      3. Outputs unit-normalized 3D view direction priors v in S^2 for the GA3CE Transformer.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def estimate_from_keypoints_3d(
        self,
        poses_3d: np.ndarray,
    ) -> torch.Tensor:
        """
        poses_3d: (N_subjects, 30, 3) 3D keypoints in camera space (mm)
        Returns: (N_subjects, 3) unit 3D view direction vectors in camera space
        """
        num_subjects = len(poses_3d)
        view_vectors = []

        for i in range(num_subjects):
            nose = poses_3d[i, 24]
            left_eye = poses_3d[i, 25]
            left_ear = poses_3d[i, 26]
            right_eye = poses_3d[i, 27]
            right_ear = poses_3d[i, 28]

            # Midpoint between ears (center of cranium):
            ear_center = (left_ear + right_ear) / 2.0
            # Midpoint between eyes:
            eye_center = (left_eye + right_eye) / 2.0

            # Anatomical face forward vector: cranium center -> nose/eyes
            forward = (nose + eye_center) / 2.0 - ear_center
            norm = np.linalg.norm(forward)
            if norm > self.eps:
                forward = forward / norm
            else:
                forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)

            view_vectors.append(forward)

        return torch.tensor(np.array(view_vectors), dtype=torch.float32)
