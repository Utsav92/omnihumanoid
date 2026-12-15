"""Three interchangeable manipulation policies over a common (obs -> action chunk) interface.
obs  = [hand-obj (3), obj xy (2), hand xyz (3), grip (1), contact force (1)]            (normalised)
chunk = K x [dhand (3), grip (1)] relative to the current hand pose  (normalised)"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn

K = 8; OBS = 10; ACT = 4      # obs includes the simulated total contact force (tactile)


def make_dataset(demos, k=K):
    O, A = [], []
    for e in demos:
        tr = np.asarray(e["traj"], np.float32); obj = np.asarray(e["obj"], np.float32); T = len(tr)
        pl = np.asarray(e["plan"], np.float32) if "plan" in e else tr          # labels come from the clean planned path
        for i in range(T - 1):
            h, g = tr[i, :3], tr[i, 3]
            idx = np.minimum(np.arange(i + 1, i + 1 + k), T - 1)
            ch = np.concatenate([pl[idx, :3] - h, pl[idx, 3:4]], 1)
            f = tr[i, 4] if tr.shape[1] > 4 else 0.0
            O.append(np.r_[h - obj, obj[:2], h, g, f]); A.append(ch)
    return np.array(O, np.float32), np.array(A, np.float32)


class Norm:
    def fit(self, O, A):
        self.om, self.os = O.mean(0), O.std(0) + 1e-4
        self.am, self.as_ = A.reshape(-1, ACT).mean(0), A.reshape(-1, ACT).std(0) + 1e-4
        return self
    def o(self, x): return (x - self.om) / self.os
    def a(self, x): return (x - self.am) / self.as_
    def inv_a(self, x): return x * self.as_ + self.am


class BCPolicy(nn.Module):
    """Behaviour cloning: MLP predicting the whole chunk, executes only the first action."""
    name = "bc"
    def __init__(self, h=256):
        super().__init__(); self.net = nn.Sequential(nn.Linear(OBS, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, K * ACT))
    def forward(self, o): return self.net(o).view(-1, K, ACT)
    def loss(self, o, a): return (self(o) - a).abs().mean()
    @torch.no_grad()
    def sample(self, o): return self(o)


class ACTPolicy(nn.Module):
    """Action Chunking Transformer (deterministic decoder variant): state token -> encoder, K learned queries -> decoder."""
    name = "act"
    def __init__(self, d=128, heads=4, layers=3):
        super().__init__()
        self.inp = nn.Linear(OBS, d); self.q = nn.Parameter(torch.randn(K, d) * 0.02); self.pos = nn.Parameter(torch.randn(K, d) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True), layers)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True), layers)
        self.out = nn.Linear(d, ACT)
    def forward(self, o):
        mem = self.enc(self.inp(o).unsqueeze(1)); q = (self.q + self.pos).unsqueeze(0).expand(len(o), -1, -1)
        return self.out(self.dec(q, mem))
    def loss(self, o, a): return (self(o) - a).abs().mean()
    @torch.no_grad()
    def sample(self, o): return self(o)


class DiffusionPolicy(nn.Module):
    """DDPM over the action chunk with an MLP epsilon-network conditioned on obs; DDIM sampling (16 steps)."""
    name = "diffusion"
    def __init__(self, h=384, steps=64):
        super().__init__(); self.T = steps
        self.net = nn.Sequential(nn.Linear(K * ACT + OBS + 32, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, K * ACT))
        b = torch.linspace(1e-4, 0.05, steps); self.register_buffer("ab", torch.cumprod(1 - b, 0))
    def temb(self, t):
        f = torch.exp(torch.arange(16, device=t.device) * -(math.log(1000) / 16)); a = t[:, None].float() * f[None]
        return torch.cat([a.sin(), a.cos()], 1)
    def eps(self, x, o, t): return self.net(torch.cat([x, o, self.temb(t)], 1))
    def loss(self, o, a):
        x0 = a.reshape(len(a), -1); t = torch.randint(0, self.T, (len(a),), device=a.device); n = torch.randn_like(x0)
        ab = self.ab[t][:, None]; xt = ab.sqrt() * x0 + (1 - ab).sqrt() * n
        return ((self.eps(xt, o, t) - n) ** 2).mean()
    @torch.no_grad()
    def sample(self, o, ddim=16):
        x = torch.randn(len(o), K * ACT); ts = torch.linspace(self.T - 1, 0, ddim).long()
        for i, t in enumerate(ts):
            tt = torch.full((len(o),), int(t)); e = self.eps(x, o, tt); ab = self.ab[t]
            x0 = (x - (1 - ab).sqrt() * e) / ab.sqrt(); abp = self.ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
            x = abp.sqrt() * x0 + (1 - abp).sqrt() * e
        return x.view(-1, K, ACT)


POLICIES = {"bc": BCPolicy, "act": ACTPolicy, "diffusion": DiffusionPolicy}


def train(kind, O, A, epochs=60, lr=1e-3, bs=256, seed=0, log=print):
    torch.manual_seed(seed); nrm = Norm().fit(O, A); m = POLICIES[kind]()
    On, An = torch.tensor(nrm.o(O)), torch.tensor(nrm.a(A)); n = len(On); nv = n // 10
    perm = torch.randperm(n); tr, va = perm[nv:], perm[:nv]
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = []
    for ep in range(epochs):
        m.train(); p = tr[torch.randperm(len(tr))]
        for s in range(0, len(p), bs):
            b = p[s:s + bs]; l = m.loss(On[b], An[b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sched.step(); m.eval()
        with torch.no_grad(): vl = float(m.loss(On[va], An[va]))
        hist.append(dict(epoch=ep, train=float(l), val=vl))
        if ep % 10 == 0: log(f"{kind} ep{ep} train {float(l):.4f} val {vl:.4f}")
    return m, nrm, hist


class Runner:
    """Closed-loop execution of a trained policy through the IK/safety stack. Executes the first `m` actions of each chunk."""
    def __init__(self, model, nrm, exec_n=8): self.m, self.n, self.exec_n = model, nrm, exec_n
    def chunk(self, hand, obj, grip, force=0.0):
        o = np.r_[hand - obj, obj[:2], hand, grip, force].astype(np.float32)
        with torch.no_grad(): c = self.m.sample(torch.tensor(self.n.o(o))[None])[0].numpy()
        return self.n.inv_a(c)
    def run(self, arm, obj, max_steps=260, thumb=None):
        from ..skills.manipulation import THUMB_TUCK
        thumb = THUMB_TUCK if thumb is None else thumb
        s = arm.s; arm.s.target[arm.hand] = np.concatenate([thumb, [0] * 4])
        for it in range(max_steps):
            hand = s.site_pos("right_grasp"); grip = arm.grip_level
            c = self.chunk(hand, obj, grip, arm.hand_contacts("bottle")[0])
            for k in range(self.exec_n):
                tgt = hand + c[k, :3]; g = float(np.clip(c[k, 3], 0, 1))
                arm.cart([tgt], speed=0.1, ds=0.02)
                if abs(g - arm.grip_level) > 0.02:
                    arm.set_hand(thumb, g, 0.6); s.step(20)       # close at the speed the demonstrator did, let contact settle
                    if g > 0.9: s.step(60)
            if arm.grip_level > 0.4 and arm.hand_contacts("bottle")[0] > 10 and s.site_pos("right_grasp")[2] > obj[2] + 0.08: break     # held and lifted: done
        s.step(100)
