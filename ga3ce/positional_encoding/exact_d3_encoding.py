import torch
import torch.nn as nn
import numpy as np


class NeRFPositionalEncoding(nn.Module):
    """
    Standard NeRF / Fourier positional encoding:
    gamma(p) = [sin(2^0 pi p), cos(2^0 pi p), ..., sin(2^{L-1} pi p), cos(2^{L-1} pi p)]
    """
    def __init__(self, num_frequencies: int, include_pi: bool = True):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_pi = include_pi
        freq_bands = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        if include_pi:
            freq_bands = freq_bands * np.pi
        self.register_buffer("freq_bands", freq_bands)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., D)
        returns: (..., D * 2 * num_frequencies)
        """
        # (..., D, 1) * (num_frequencies,) -> (..., D, num_frequencies)
        angles = x.unsqueeze(-1) * self.freq_bands
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        # (..., D, num_frequencies, 2) -> (..., D * 2 * num_frequencies)
        stacked = torch.stack([sin, cos], dim=-1)
        return stacked.flatten(start_dim=-3)


class GA3CED3PositionalEncoding(nn.Module):
    """
    D3 Positional Encoding according to GA3CE paper (Section 3.2, Supp B.1):
      gamma~(p) = gamma(p / ||p||) (x) gamma(||p||)
    where (x) denotes concatenation.

    For Pose (P'_pose):
      - direction (S2): C_dir = 6 (1 frequency band across 3 coordinates -> 3 * 2 = 6)
      - distance (R):   C_dist = 4 (2 frequency bands across 1 scalar -> 1 * 2 * 2 = 4)
      - C_keypoint = 6 + 4 = 10 per joint.
      - Across 15 keypoints: 15 * 10 = 150.

    For Objects (P'_object):
      - C_latent = 256.
      - direction: C_dir_latent = 128 (using linear projection from Fourier bands to 128)
      - distance:  C_dist_latent = 128 (using linear projection from Fourier bands to 128)
      - C_latent = 128 + 128 = 256.
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        # Pose encodings: exactly 6 and 4 dimensions
        self.pose_dir_enc = NeRFPositionalEncoding(num_frequencies=1)  # 3 * 2 = 6
        self.pose_dist_enc = NeRFPositionalEncoding(num_frequencies=2) # 1 * 4 = 4

        # Object encodings: target 128 and 128 -> 256
        self.obj_raw_dir_enc = NeRFPositionalEncoding(num_frequencies=16)  # 3 * 32 = 96
        self.obj_raw_dist_enc = NeRFPositionalEncoding(num_frequencies=32) # 1 * 64 = 64
        self.proj_obj_dir = nn.Linear(96, 128)
        self.proj_obj_dist = nn.Linear(64, 128)

    def encode_pose(self, pose_points: torch.Tensor) -> torch.Tensor:
        """
        pose_points: (..., 15, 3) normalized pose keypoints
        returns: (..., 15, 10)
        """
        dist = torch.linalg.vector_norm(pose_points, dim=-1, keepdim=True)
        dir_vec = pose_points / dist.clamp_min(self.eps)

        dir_feat = self.pose_dir_enc(dir_vec)   # (..., 15, 6)
        dist_feat = self.pose_dist_enc(dist)    # (..., 15, 4)
        return torch.cat([dir_feat, dist_feat], dim=-1) # (..., 15, 10)

    def encode_objects(self, obj_points: torch.Tensor) -> torch.Tensor:
        """
        obj_points: (..., N, 3) subject-relative 3D object positions
        returns: (..., N, 256)
        """
        dist = torch.linalg.vector_norm(obj_points, dim=-1, keepdim=True)
        dir_vec = obj_points / dist.clamp_min(self.eps)

        raw_dir = self.obj_raw_dir_enc(dir_vec)    # (..., N, 96)
        raw_dist = self.obj_raw_dist_enc(dist)     # (..., N, 64)

        feat_dir = self.proj_obj_dir(raw_dir)      # (..., N, 128)
        feat_dist = self.proj_obj_dist(raw_dist)   # (..., N, 128)
        return torch.cat([feat_dir, feat_dist], dim=-1) # (..., N, 256)


class ViewDirectionEncoding(nn.Module):
    """
    Standard positional encoding for view direction v':
    gamma_view: S^2 -> R^{C_gaze}
    With C_gaze = 106 (Paper Sec 3.4).
    """
    def __init__(self, c_gaze: int = 106):
        super().__init__()
        self.c_gaze = c_gaze
        self.raw_enc = NeRFPositionalEncoding(num_frequencies=16) # 3 * 32 = 96
        self.proj = nn.Linear(96, c_gaze)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """
        v: (..., 3) view direction vector
        returns: (..., 106)
        """
        raw = self.raw_enc(v)
        return self.proj(raw)

