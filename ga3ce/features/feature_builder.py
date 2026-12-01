from typing import Optional, Tuple
import torch
import torch.nn as nn
import numpy as np

from ga3ce.positional_encoding.exact_d3_encoding import (
    GA3CED3PositionalEncoding,
    ViewDirectionEncoding,
)


class GA3CEFeatureBuilder(nn.Module):
    """
    Builds the exact human and object features for the GA3CE Transformer:
      1. E_object: (B, N_obj, 256) via D3 positional encoding of relative 3D object points
      2. E_pose:   (B, 15, 10) -> flattened to (B, 150)
      3. E_view:   (B, 106) via view direction positional encoding
      4. E_subject: E_view (x) E_pose -> (B, 106 + 150) = (B, 256)
    """
    def __init__(self, c_latent: int = 256, c_gaze: int = 106):
        super().__init__()
        self.c_latent = c_latent
        self.c_gaze = c_gaze
        self.c_pose = 15 * 10  # 15 keypoints * 10 dims = 150
        assert c_gaze + self.c_pose == c_latent, (
            f"Subject dimensions must sum to C_latent={c_latent}, "
            f"got C_gaze={c_gaze} + C_pose={self.c_pose} = {c_gaze + self.c_pose}"
        )

        self.d3_encoder = GA3CED3PositionalEncoding()
        self.view_encoder = ViewDirectionEncoding(c_gaze=c_gaze)

    def forward(
        self,
        positions_3d_relative: torch.Tensor,
        normalized_poses: torch.Tensor,
        view_directions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inputs:
          positions_3d_relative: (B, N_objects, 3) relative coordinates in head frame
          normalized_poses:      (B, 15, 3) normalized 15 keypoints
          view_directions:       (B, 3) view direction unit vector in egocentric space
                                 Default: [0, 0, 1] aligned along z-axis (Paper Eq. 2)

        Returns:
          object_features:  (B, N_objects, 256)
          subject_features: (B, 1, 256)
          view_directions:  (B, 3)
        """
        batch_size = normalized_poses.shape[0]
        device = normalized_poses.device

        if view_directions is None:
            # Under GA3CE cyclotorsion normalization, view direction aligns with positive z-axis:
            # v' = z = [0, 0, 1] (Paper Eq. 2)
            view_directions = torch.tensor(
                [[0.0, 0.0, 1.0]], dtype=torch.float32, device=device
            ).expand(batch_size, 3)

        # 1. Encode Object Features: E_object in R^{N_obj x 256}
        object_features = self.d3_encoder.encode_objects(positions_3d_relative)

        # 2. Encode Pose Features: E_pose in R^{15 x 10} -> flattened to R^{150}
        pose_enc = self.d3_encoder.encode_pose(normalized_poses)
        pose_features = pose_enc.reshape(batch_size, self.c_pose)

        # 3. Encode View Features: E_view in R^{106}
        view_features = self.view_encoder(view_directions)

        # 4. Concatenate Subject Features: E_subject = E_view (x) E_pose in R^{256}
        subject_features = torch.cat([view_features, pose_features], dim=-1).unsqueeze(1)

        return object_features, subject_features, view_directions

