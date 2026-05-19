from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F

def compute_task_pos_weight(y: torch.Tensor, attn_mask: torch.Tensor, clip: float = 20.0) -> torch.Tensor:
    # y: [B,T,M] in {0,1}
    B, T, M = y.shape
    mask = attn_mask.unsqueeze(-1).float()
    y_m = y * mask
    pos = y_m.sum(dim=(0,1))
    neg = mask.sum(dim=(0,1)) - pos
    w = neg / (pos + 1e-8)
    w = torch.clamp(w, 1.0, clip)
    return w  # [M]

def multitask_bce_loss(logits: torch.Tensor, y: torch.Tensor, attn_mask: torch.Tensor, pos_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    # logits,y: [B,T,M]; attn_mask: [B,T]
    mask = attn_mask.unsqueeze(-1).float()
    if pos_weight is not None:
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    else:
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    loss = (loss * mask).sum() / (mask.sum() + 1e-8)
    return loss
