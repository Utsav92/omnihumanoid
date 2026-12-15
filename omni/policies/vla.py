"""A small skill-level vision-language-action model for the two-hand carry.

Input : head-camera image (counter band), the text prompt, the robot's pose (x, y, yaw).
Output: for each hand, which kind of object it takes (bottle / red cube / green cube / plate) and where that object is on the counter (world x, y).
The walking and the arm motions are NOT produced by this model: a learned walker and inverse kinematics execute the decisions.
Language is a bag of words (the prompts are short and order-free), fused into the image features by FiLM so the prompt decides what to look for."""
from __future__ import annotations
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["bottle", "red", "green", "plate"]
VOCAB = ["<unk>", "pick", "up", "the", "and", "carry", "to", "other", "table", "bring", "two", "take", "leave", "both", "on", "grab", "walk", "second", "put", "them", "down", "move", "i", "want",
         "blue", "bottle", "water", "red", "cube", "cubes", "block", "blocks", "box", "boxes", "green", "white", "plate", "dish", "one", "a"]
W2I = {w: i for i, w in enumerate(VOCAB)}


def tokenize(text: str) -> list[int]:
    return [W2I.get(w, 0) for w in re.findall(r"[a-z]+", text.lower())]


def bow(texts) -> torch.Tensor:
    out = torch.zeros(len(texts), len(VOCAB))
    for i, t in enumerate(texts):
        for k in tokenize(t): out[i, k] += 1.0
    return (out > 0).float()


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__(); self.c1 = nn.Conv2d(cin, cout, 3, stride, 1); self.c2 = nn.Conv2d(cout, cout, 3, 1, 1); self.n1 = nn.GroupNorm(8, cout); self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1, stride) if (cin != cout or stride != 1) else nn.Identity()
    def forward(self, x, g=None, b=None):
        h = F.relu(self.n1(self.c1(x))); h = self.n2(self.c2(h))
        if g is not None: h = h * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return F.relu(h + self.skip(x))


class VLA(nn.Module):
    def __init__(self, width=32, d_text=64):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(len(VOCAB), d_text), nn.ReLU(), nn.Linear(d_text, d_text), nn.ReLU())
        ch = [width, width * 2, width * 4, width * 4]
        self.stem = nn.Sequential(nn.Conv2d(3, width, 5, 2, 2), nn.GroupNorm(8, width), nn.ReLU())
        self.blocks = nn.ModuleList([Block(width, ch[0], 1), Block(ch[0], ch[1], 2), Block(ch[1], ch[2], 2), Block(ch[2], ch[3], 2)])
        self.film = nn.ModuleList([nn.Linear(d_text, 2 * c) for c in ch])
        self.pos_embed = nn.Linear(3, 64)
        # spatial softmax keeps where things are; plus a pooled summary
        self.kp = nn.Conv2d(ch[3], 32, 1)
        self.head = nn.Sequential(nn.Linear(32 * 2 + ch[3] + d_text + 64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.cls = nn.Linear(256, 8)      # right class (4), left class (4)
        self.xy = nn.Linear(256, 4)       # right xy, left xy (metres, world)
        self.register_buffer("xy_mu", torch.tensor([0.4, 0.0, 0.4, 0.0])); self.register_buffer("xy_sd", torch.tensor([0.05, 0.3, 0.05, 0.3]))

    def forward(self, img, words, pose):
        x = (img.float() / 255.0 - 0.5) / 0.25                       # B,3,H,W
        t = self.text(words); h = self.stem(x)
        for blk, f in zip(self.blocks, self.film):
            g, b = f(t).chunk(2, dim=1); h = blk(h, 0.5 * torch.tanh(g), 0.5 * b)
        B, C, H, W = h.shape; k = self.kp(h).flatten(2); a = F.softmax(k, dim=-1)
        ys = torch.linspace(-1, 1, H, device=h.device); xs = torch.linspace(-1, 1, W, device=h.device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij"); ex = (a * gx.flatten()[None, None]).sum(-1); ey = (a * gy.flatten()[None, None]).sum(-1)
        z = torch.cat([ex, ey, h.mean((2, 3)), t, F.relu(self.pos_embed(pose))], 1); z = self.head(z)
        out = self.cls(z).view(B, 2, 4); xy = self.xy(z) * self.xy_sd + self.xy_mu
        return out, xy.view(B, 2, 2)

    @torch.no_grad()
    def decide(self, img_np, text: str, pose):
        """One decision: returns ((right_class, left_class), right_xy, left_xy)."""
        dev = next(self.parameters()).device; self.eval()
        im = torch.as_tensor(img_np[None]).permute(0, 3, 1, 2).to(dev); w = bow([text]).to(dev); p = torch.as_tensor(np.asarray(pose, np.float32)[None]).to(dev)
        c, xy = self(im, w, p)
        return (CLASSES[int(c[0, 0].argmax())], CLASSES[int(c[0, 1].argmax())]), xy[0, 0].cpu().numpy(), xy[0, 1].cpu().numpy()
