import sys
from pathlib import Path
from typing import Optional, Union, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

# Path to the verified baseline checkpoint
DEFAULT_WEIGHT_PATH = (
    Path(__file__).resolve().parents[3]
    / "dynamic-3d-gaze-from-afar"
    / "models"
    / "weights"
    / "gazenet_GAFA.pth"
)


class GAFAViewEstimator(nn.Module):
    """
    Appearance-based View Direction Estimator (f_view) using the verified GAFA weights.
    Loads HBNet + GazeModule from dynamic-3d-gaze-from-afar directly in the ga3ce environment.
    Estimates initial 3D view direction v in S^2 from head image patches.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        ckpt_path = Path(checkpoint_path or DEFAULT_WEIGHT_PATH)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"GAFA pretrained weights not found at: {ckpt_path}")

        # Add sibling repo to sys.path dynamically for model definition import
        sibling_repo = ckpt_path.parents[2]
        if str(sibling_repo) not in sys.path:
            sys.path.insert(0, str(sibling_repo))

        from models.hbnet import HBNet
        from models.gazenet import GazeModule

        self.hbnet = HBNet()
        self.gazemodule = GazeModule(n_frames=7)

        # Load weights
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["state_dict"]

        # Filter state dict for hbnet and gazemodule
        hb_dict = {}
        gm_dict = {}
        for k, v in state_dict.items():
            if k.startswith("hbnet."):
                hb_dict[k[len("hbnet.") :]] = v
            elif k.startswith("gazemodule."):
                gm_dict[k[len("gazemodule.") :]] = v

        self.hbnet.load_state_dict(hb_dict, strict=True)
        self.gazemodule.load_state_dict(gm_dict, strict=True)

        self.to(self.device)
        self.eval()

        self.preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    @torch.no_grad()
    def estimate_from_head_crops(
        self,
        head_images: List[Image.Image],
    ) -> torch.Tensor:
        """
        Takes a list of PIL Images (head crops) and predicts 3D view direction vectors v.
        Returns: (N, 3) normalized unit vectors in camera frame.
        """
        if not head_images:
            return torch.empty((0, 3), dtype=torch.float32, device=self.device)

        tensors = torch.stack([self.preprocess(img) for img in head_images]).to(
            self.device
        )
        # Pass through backbone
        shared = self.hbnet.featurenet(tensors)
        head_feat = self.hbnet.headnet(shared)  # (N, 1280, 1, 1)
        feat_flat = head_feat.flatten(start_dim=1)  # (N, 1280)

        # Feed to orientation prediction
        traj_dummy = torch.zeros((len(head_images), 1, 32), device=self.device)
        body_dummy = torch.zeros((len(head_images), 1, 1280), device=self.device)
        head_in = feat_flat.unsqueeze(1)  # (N, 1, 1280)

        temporal = self.hbnet.temporal_alignment([head_in, body_dummy, traj_dummy])
        head_dir, _ = self.hbnet.head_vmf(temporal.squeeze(1))

        # Normalize to unit 3D direction vector: S^2
        head_dir = F.normalize(head_dir, p=2, dim=-1)
        return head_dir
