"""Frozen per-frame feature extractors.

Each frame is encoded as the concatenation of several crops:
  * "full"   - the whole broadcast frame (umpire signal, crowd, boundary shots)
  * "center"  - the middle of the frame, where pitch/batter/keeper sit in the
                standard end-on view
* "batting" - the batting end of the pitch in the end-on view (crease, wide lines,
                striker, keeper) at higher resolution: where a wide / leg-bye is decided
"""
from __future__ import annotations

import numpy as np
import torch

# name -> (Hugging Face repo, offline random-init config for smoke tests)
CLIP_MODELS = {
    "clip": ("openai/clip-vit-base-patch32", dict(projection_dim=512)),
    "clip-l": ("openai/clip-vit-large-patch14",          # ~4x compute, stronger features (GPU)
               dict(hidden_size=1024, intermediate_size=4096, num_attention_heads=16,
                    num_hidden_layers=24, patch_size=14, projection_dim=768)),
}

CROPS = {
    "full": (0.0, 0.0, 1.0, 1.0),          # x0, y0, x1, y1 as fractions
    "center": (0.25, 0.2, 0.75, 0.9),
    "batting": (0.15, 0.12, 0.90, 0.62),
}


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _crop(img: np.ndarray, box) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


class FrameEncoder:
    """Wraps a frozen image backbone. encode(list of RGB uint8) -> [N, dim]."""

    def __init__(self, name: str = "clip", crops=("full", "center", "batting"),
                 device: str = "auto", pretrained: bool = True):
        self.name = name
        self.crops = list(crops)
        self.device = pick_device(device)
        self.pretrained = pretrained
        if name in CLIP_MODELS:
            self._init_clip(pretrained, name)
        elif name == "resnet50":
            self._init_resnet(pretrained)
        elif name == "pix":  # debug only: 16x9 RGB thumbnail, no network
            self.model, self.base_dim = torch.nn.Identity(), 16 * 9 * 3
        else:
            raise ValueError(f"Unknown backbone {name}; use one of {list(CLIP_MODELS)}, 'resnet50', 'pix'")
        self.model.eval().to(self.device)
        self.dim = self.base_dim * len(self.crops)

    # --- backbones -------------------------------------------------------
    def _init_clip(self, pretrained: bool, name: str = "clip"):
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        repo, offline_cfg = CLIP_MODELS[name]
        if pretrained:
            self.model = CLIPVisionModelWithProjection.from_pretrained(repo)
        else:  # random weights: only for offline smoke tests
            self.model = CLIPVisionModelWithProjection(CLIPVisionConfig(**offline_cfg))
        self.base_dim = self.model.config.projection_dim
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

    def _init_resnet(self, pretrained: bool):
        import torchvision
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.model = torchvision.models.resnet50(weights=weights)
        self.model.fc = torch.nn.Identity()
        self.base_dim = 2048
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    # --- encoding --------------------------------------------------------
    def _prep(self, imgs: list[np.ndarray]) -> torch.Tensor:
        import cv2
        arr = np.stack([cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in imgs])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.name in CLIP_MODELS:
            out = self.model(pixel_values=x).image_embeds
        else:
            out = self.model(x)
        return torch.nn.functional.normalize(out, dim=-1)

    @torch.no_grad()
    def encode(self, frames: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        if not frames:
            return np.zeros((0, self.dim), np.float32)
        if self.name == "pix":
            import cv2
            return np.stack([np.concatenate([
                cv2.resize(_crop(f, CROPS[c]), (16, 9), interpolation=cv2.INTER_AREA).ravel() / 255.0
                for c in self.crops]) for f in frames]).astype(np.float32)
        feats = []
        for i in range(0, len(frames), batch_size):
            chunk = frames[i:i + batch_size]
            per_crop = []
            for c in self.crops:
                x = self._prep([_crop(f, CROPS[c]) for f in chunk]).to(self.device)
                # half precision on the GPU: ~2x faster, same features to ~3 decimals
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
                    per_crop.append(self._forward(x).float().cpu())
            feats.append(torch.cat(per_crop, dim=1))
        return torch.cat(feats).numpy().astype(np.float32)

    def describe(self) -> dict:
        return {"backbone": self.name, "crops": self.crops, "dim": self.dim,
                "pretrained": self.pretrained}
