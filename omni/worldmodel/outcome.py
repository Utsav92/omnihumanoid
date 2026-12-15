"""Action-conditioned outcome world model for grasping: (object pose, candidate grasp) -> predicted consequences.
Deep ensemble of MLPs; ensemble disagreement is the uncertainty estimate. Trained only on simulator interaction data."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

IN = ["obj_x", "obj_y", "off_x", "off_y"]
OUT = ["success", "knocked", "force", "slip", "dz"]


class Net(nn.Module):
    def __init__(self, i=4, h=128, o=5):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))

    def forward(self, x): return self.f(x)


class OutcomeWorldModel:
    def __init__(self, n_models=5, seed=0):
        self.nets = [Net() for _ in range(n_models)]
        self.mu = None; self.sd = None; self.seed = seed; self.ymu = None; self.ysd = None

    def _prep(self, X): return torch.tensor((np.asarray(X, np.float32) - self.mu) / self.sd)

    def fit(self, X, Y, epochs=300, lr=2e-3, val=None):
        X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float32)
        Yt = Y[:, [0, 1, 2, 3, 4]].copy(); Yt[:, 2] /= 100.0           # force scale
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        rng = np.random.default_rng(self.seed); hist = []
        for k, net in enumerate(self.nets):
            idx = rng.integers(0, len(X), len(X))                          # bootstrap resample
            xb, yb = self._prep(X[idx]), torch.tensor(Yt[idx])
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for ep in range(epochs):
                perm = torch.randperm(len(xb))
                for s in range(0, len(xb), 128):
                    b = perm[s:s + 128]; p = net(xb[b])
                    loss = nn.functional.binary_cross_entropy_with_logits(p[:, :2], yb[b][:, :2]) + nn.functional.mse_loss(p[:, 2:], yb[b][:, 2:])
                    opt.zero_grad(); loss.backward(); opt.step()
                sched.step()
            hist.append(float(loss))
        return hist

    @torch.no_grad()
    def predict(self, X):
        x = self._prep(X); outs = []
        for n in self.nets:
            n.eval(); p = n(x); p = torch.cat([torch.sigmoid(p[:, :2]), p[:, 2:3] * 100, p[:, 3:]], 1); outs.append(p.numpy())
        outs = np.stack(outs)
        return outs.mean(0), outs.std(0)                                  # mean, epistemic std

    def save(self, path):
        torch.save(dict(nets=[n.state_dict() for n in self.nets], mu=self.mu, sd=self.sd), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False); m = cls(len(d["nets"]))
        for n, s in zip(m.nets, d["nets"]): n.load_state_dict(s)
        m.mu, m.sd = d["mu"], d["sd"]; return m


def choose_grasp(model, obj_xy, n_samples=400, rng=None, risk=1.0, max_force=150.0):
    """Counterfactual planning: sample candidate grasp offsets, predict outcomes, pick the highest risk-adjusted success
    with predicted force below the limit. Returns (offset, table of alternatives)."""
    rng = rng or np.random.default_rng(0)
    cand = np.stack([rng.uniform(-0.05, 0.05, n_samples), rng.uniform(-0.05, 0.03, n_samples)], 1)
    X = np.concatenate([np.tile(obj_xy[:2], (n_samples, 1)), cand], 1)
    mu, sd = model.predict(X)
    score = mu[:, 0] - risk * sd[:, 0] - 0.5 * mu[:, 1] - 0.3 * (mu[:, 2] > max_force)
    order = np.argsort(-score)
    table = [dict(offset=cand[i].tolist(), p_success=float(mu[i, 0]), p_success_std=float(sd[i, 0]), p_knock=float(mu[i, 1]),
                  force=float(mu[i, 2])) for i in order[:5]]
    return cand[order[0]], table
