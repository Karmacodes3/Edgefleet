"""Temporal head that turns a sequence of frame features into an outcome class."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    def __init__(self, dim: int, kernel: int = 5, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        pad = (kernel - 1) // 2 * dilation
        self.conv = nn.Conv1d(dim, dim, kernel, padding=pad, dilation=dilation)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):  # x [B,T,C], mask [B,T] (True = valid)
        y = self.conv((x * mask.unsqueeze(-1)).transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.gelu(self.norm(y)))


class ActivityHead(nn.Module):
    """Frame features -> temporal convs -> attention + max pooling -> logits."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256,
                 n_blocks: int = 3, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout),
                                 nn.Linear(in_dim, hidden), nn.GELU())
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden, dilation=2 ** i, dropout=dropout) for i in range(n_blocks)])
        self.att = nn.Linear(hidden, 1)
        self.cls = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, n_classes))
        # classes that occur in the training data; the others can never be predicted
        # (saved with the weights, so inference uses the same mask)
        self.register_buffer("class_mask", torch.ones(n_classes, dtype=torch.bool))

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, mask)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        att_pool = (w * h).sum(1)
        max_pool = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        logits = self.cls(torch.cat([att_pool, max_pool], dim=-1))
        return logits.masked_fill(~self.class_mask, -1e4)


def save_checkpoint(path, model: ActivityHead, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, device="cpu") -> tuple[ActivityHead, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ck["meta"]
    model = ActivityHead(m["in_dim"], len(m["classes"]), hidden=m["hidden"],
                         n_blocks=m["n_blocks"], dropout=0.0)
    sd = dict(ck["state_dict"])
    sd.setdefault("class_mask", torch.ones(len(m["classes"]), dtype=torch.bool))  # older checkpoints
    model.load_state_dict(sd)
    return model.to(device).eval(), m
