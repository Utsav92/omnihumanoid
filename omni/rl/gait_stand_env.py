"""Walk-then-stand curriculum for the gait policy: walk 1.5-4 s, then stand still for 3-6 s while the arms reach around (the
shape of 'walk up to the table, stop, pick'). Sometimes a hand holds a load while walking. Subclass of the base gait env."""
from __future__ import annotations
import numpy as np
from .gait_env import G1GaitEnv
from ..control import gait as G


class G1GaitStandEnv(G1GaitEnv):
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed, options)
        self.mode = "walk"; self.t_left = self.rng.uniform(1.5, 4.0); self.cmd = self._walk_cmd(); self.goal = [None, None]
        return self._obs(), info

    def _walk_cmd(self):
        u = self.rng.uniform
        c = np.array([u(0.25, G.VMAX), u(-0.1, 0.1), u(-0.5, 0.5)]); return c

    def _reach_pose(self, k):
        j = self.arms[k]; return np.clip(self.arm0[j] + self.rng.normal(0, 0.5, len(j)), self.lo[j], self.hi[j])

    def step(self, a):
        # arm disturbance: during standing the arms move to random poses like a reach; they stay there while walking half the time
        for k in range(2):
            if self.mode == "stand" and self.goal[k] is not None:
                j = self.arms[k]; cur = self.target[j]; self.target[j] = cur + 0.06 * (self.goal[k] - cur); self.carry[k] = self.target[j].copy()
        obs, r, term, trunc, info = super().step(a)
        self.t_left -= G.DT
        if self.t_left <= 0:
            if self.mode == "walk":
                self.mode = "stand"; self.t_left = self.rng.uniform(3.0, 6.0); self.cmd = np.zeros(3)
                self.goal = [self._reach_pose(k) if self.rng.random() < 0.6 else None for k in range(2)]
            else:
                self.mode = "walk"; self.t_left = self.rng.uniform(1.5, 4.0); self.cmd = self._walk_cmd()
                for k in range(2):
                    self.goal[k] = None
                    if self.rng.random() < 0.5: self.carry[k] = None      # arm swings again; otherwise it keeps carrying
        elif self.mode == "stand" and G.moving(self.cmd): self.cmd = np.zeros(3)   # base env may have changed the command
        elif self.mode == "walk" and not G.moving(self.cmd): self.cmd = self._walk_cmd()
        return self._obs(), r, term, trunc, info
