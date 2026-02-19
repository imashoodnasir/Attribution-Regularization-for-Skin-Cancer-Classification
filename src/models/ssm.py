
from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch=16, in_ch=3, dim=256):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch, bias=True)
        self.nh = img_size // patch
        self.nw = img_size // patch
        self.num_tokens = self.nh * self.nw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B,C,H,W -> B,dim,nh,nw -> B,T,dim
        z = self.proj(x)
        z = z.flatten(2).transpose(1, 2).contiguous()
        return z

class SimpleSSMBlock(nn.Module):
    """Lightweight state-space block scanning tokens.
    h_t = tanh( A h_{t-1} + B x_t ), y_t = C h_t + D x_t
    """
    def __init__(self, dim: int):
        super().__init__()
        self.A = nn.Linear(dim, dim, bias=False)
        self.B = nn.Linear(dim, dim, bias=False)
        self.C = nn.Linear(dim, dim, bias=False)
        self.D = nn.Linear(dim, dim, bias=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4*dim),
            nn.GELU(),
            nn.Linear(4*dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B,T,D
        B, T, D = x.shape
        h = torch.zeros((B, D), device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            xt = x[:, t, :]
            h = torch.tanh(self.A(h) + self.B(xt))
            yt = self.C(h) + self.D(xt)
            ys.append(yt)
        y = torch.stack(ys, dim=1)
        y = self.norm(x + y)
        y = y + self.ff(y)
        return y

class StateSpaceVisionModel(nn.Module):
    def __init__(self, img_size=224, patch=16, dim=256, depth=4, num_classes=2, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=img_size, patch=patch, dim=dim)
        self.pos = nn.Parameter(torch.zeros(1, self.patch_embed.num_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([SimpleSSMBlock(dim) for _ in range(depth)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.patch_embed(x)
        tok = tok + self.pos
        tok = self.drop(tok)
        for blk in self.blocks:
            tok = blk(tok)
        # global average over tokens
        feat = tok.mean(dim=1)
        logits = self.head(feat)
        return logits
