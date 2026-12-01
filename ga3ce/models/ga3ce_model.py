from typing import Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from ga3ce.features.feature_builder import GA3CEFeatureBuilder
from ga3ce.transformer.gaze_transformer import GazeTransformer


class GA3CEModel(nn.Module):
    """
    Unified GA3CE Model (CVPR 2025):
      1. Converts normalized human poses and 3D object positions into high-dimensional
         representations via D3 positional encoding (GA3CEFeatureBuilder).
      2. Passes subject tokens and object tokens through the GazeTransformer with
         gaze-cone cross-attention bias.
      3. Predicts egocentric residual gaze vector g'.
      4. Reconstructs camera-space 3D gaze vector:
           g = R_cyclo^T @ g' + v
         normalized to unit length: g / ||g||.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        num_heads: int = 2,
        feedforward_dim: int = 512,
        dropout: float = 0.1,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.eps = eps

        # 1. Feature builder (D3 encoding for objects, pose, and view prior)
        self.feature_builder = GA3CEFeatureBuilder(c_latent=latent_dim, c_gaze=106)

        # 2. Gaze-aware Transformer
        self.transformer = GazeTransformer(
            object_dim=latent_dim,
            subject_dim=latent_dim,
            hidden_dim=latent_dim,
            num_heads=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
        )

    def forward(
        self,
        positions_3d_relative: torch.Tensor,
        normalized_poses: torch.Tensor,
        R_cyclo: torch.Tensor,
        view_directions: Optional[torch.Tensor] = None,
        object_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
          positions_3d_relative: (B, N_objects, 3) relative coordinates in head frame
          normalized_poses:      (B, 15, 3) normalized 15 keypoints
          R_cyclo:               (B, 3, 3) cyclotorsion rotation matrix
          view_directions:       (B, 3) view direction unit vector in camera frame (optional)
          object_padding_mask:   (B, N_objects) boolean mask (True = padding)

        Returns:
          Dictionary with:
            - 'gaze_3d': (B, 3) predicted unit 3D gaze vector in camera frame
            - 'residual_gaze': (B, 3) raw residual gaze in egocentric space
            - 'attention_bias': (B, N_objects) gaze cone attention bias
        """
        batch_size = normalized_poses.shape[0]
        device = normalized_poses.device

        # If view direction prior is not supplied, default to camera Z-axis [0, 0, 1]
        if view_directions is None:
            v_cam = torch.tensor(
                [[0.0, 0.0, 1.0]], dtype=torch.float32, device=device
            ).expand(batch_size, 3)
        else:
            v_cam = F.normalize(view_directions, p=2, dim=-1, eps=self.eps)

        # In egocentric space, the view direction aligns with positive z-axis:
        # v' = z = [0, 0, 1] (Paper Eq. 2)
        v_ego = torch.tensor(
            [[0.0, 0.0, 1.0]], dtype=torch.float32, device=device
        ).expand(batch_size, 3)

        # 1. Build features (D3 encoding)
        object_features, subject_features, _ = self.feature_builder(
            positions_3d_relative=positions_3d_relative,
            normalized_poses=normalized_poses,
            view_directions=v_ego,
        )

        # 2. Transformer forward pass with gaze-cone bias
        transformer_outputs = self.transformer(
            object_features=object_features,
            subject_features=subject_features,
            view_directions=v_ego,
            object_positions=positions_3d_relative,
            object_padding_mask=object_padding_mask,
        )

        # Residual gaze prediction in egocentric frame: g' in R^3
        residual_gaze = transformer_outputs["residual_gaze"]  # (B, 3)

        # 3. Reconstruct 3D gaze direction in camera frame (Paper Eq. 3.3):
        # g = R_cyclo^T @ g' + v
        # R_cyclo is (B, 3, 3), R_cyclo^T is (B, 3, 3)
        R_cyclo_inv = R_cyclo.transpose(-2, -1)
        # (B, 3, 3) @ (B, 3, 1) -> (B, 3, 1) -> (B, 3)
        rotated_residual = torch.bmm(
            R_cyclo_inv, residual_gaze.unsqueeze(-1)
        ).squeeze(-1)

        gaze_cam_unnorm = rotated_residual + v_cam
        gaze_cam = F.normalize(gaze_cam_unnorm, p=2, dim=-1, eps=self.eps)

        return {
            "gaze_3d": gaze_cam,
            "residual_gaze": residual_gaze,
            "attention_bias": transformer_outputs["attention_bias"].squeeze(1),
            "encoded_objects": transformer_outputs["encoded_objects"],
        }
