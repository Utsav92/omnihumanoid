"""Multimodal fusion Transformer policy.
Frozen pretrained DINOv2-S (cached CLS+pooled patch features) -> projection; trainable encoders for depth, language, audio,
tactile, wrench, proprioception, spatial-graph tokens and previous action. Modality + temporal embeddings, missing-modality
masks, cross-attention from learned action queries to the fused tokens, self-attention over the fused sequence."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

MODS = ["vision", "depth", "language", "audio", "tactile", "wrench", "proprio", "spatial", "prev_action"]
K = 8; ACT = 4; H = 2   # chunk length, action dim, observation history


def mlp(i, d, h=None):
    h = h or d; return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, d))


class Fusion(nn.Module):
    def __init__(self, d=384, layers=6, heads=6, ff=1536, vis_dim=384):
        super().__init__()
        self.d = d
        self.enc = nn.ModuleDict(dict(
            vision=mlp(vis_dim * 2, d, 2 * d), language=nn.Embedding(8, d), audio=nn.Sequential(nn.Conv1d(1, 32, 5, 2), nn.GELU(), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(128, d)),
            tactile=mlp(7, d), wrench=mlp(6, d), proprio=mlp(10 + 3 + 1, d),
            prev_action=mlp(ACT, d)))
        self.depth = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, d))
        self.spatial = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))                    # per-object token (class one-hot + xy)
        self.mod_emb = nn.Parameter(torch.randn(len(MODS), d) * 0.02); self.time_emb = nn.Parameter(torch.randn(H, d) * 0.02)
        self.missing = nn.Parameter(torch.randn(len(MODS), d) * 0.02)
        self.self_attn = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, 0.1, batch_first=True, norm_first=True), layers)
        self.queries = nn.Parameter(torch.randn(K, d) * 0.02)
        self.cross = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, ff, 0.1, batch_first=True, norm_first=True), 3)
        self.head = nn.Linear(d, ACT)
        self.aux_obj = nn.Linear(d, 3)          # auxiliary: object position in the hand frame (shared latent keeps geometry)
        self.conf = nn.Parameter(torch.zeros(len(MODS)))   # learned per-modality confidence weighting (log-gain)

    def tokens(self, b, mask):
        """b: dict of tensors with a leading [B, H] history dim. mask: [B, len(MODS)] bool, True = modality present."""
        B = b["proprio"].shape[0]; toks = []
        for h in range(H):
            per = []
            per.append(self.enc["vision"](b["vision"][:, h])); per.append(self.depth(b["depth"][:, h]))
            per.append(self.enc["language"](b["lang"][:, h])); per.append(self.enc["audio"](b["audio"][:, h]))
            per.append(self.enc["tactile"](b["tactile"][:, h])); per.append(self.enc["wrench"](b["wrench"][:, h]))
            per.append(self.enc["proprio"](b["proprio"][:, h]))
            per.append(self.spatial(b["spatial"][:, h]).mean(1)); per.append(self.enc["prev_action"](b["prev_action"][:, h]))
            for m, t in enumerate(per):
                t = t * torch.exp(self.conf[m])                                              # confidence weighting
                t = torch.where(mask[:, m:m + 1], t, self.missing[m].expand(B, -1))         # missing-modality token
                toks.append(t + self.mod_emb[m] + self.time_emb[h])
        return torch.stack(toks, 1)

    def forward(self, b, mask):
        x = self.self_attn(self.tokens(b, mask))
        q = self.queries.unsqueeze(0).expand(len(x), -1, -1)
        z = self.cross(q, x)
        return self.head(z), self.aux_obj(x.mean(1))


def param_count(m): return sum(p.numel() for p in m.parameters())
