"""Ankle-strategy standing balance: feedback of whole-body COM error (relative to the support polygon centre)
onto ankle pitch/roll targets, plus damping on COM velocity. Model-based, no learning."""
from __future__ import annotations
import numpy as np
import mujoco


class StandingBalancer:
    def __init__(self, sim, kp=(1.2, 1.2), kd=(0.25, 0.25), sign=(1.0, 1.0)):
        self.sim = sim
        m = sim.m
        self.ids = {n: sim.idx[n] for n in ("left_ankle_pitch_joint", "right_ankle_pitch_joint",
                                            "left_ankle_roll_joint", "right_ankle_roll_joint")}
        self.base = None
        self.kp, self.kd, self.sign = np.array(kp), np.array(kd), np.array(sign)
        self.pel = m.body("pelvis").id
        self.lf, self.rf = m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
        self.ref = None
        self.prev = None
        self.rate = 0.0
        self.com_vel = np.zeros(3)

    def capture(self):
        """Record the nominal standing COM offset relative to the feet (called after reset)."""
        self.ref = self._com_err_raw()
        self.base = {k: self.sim.target[i] for k, i in self.ids.items()}

    def _com(self):
        s = self.sim
        return s.d.subtree_com[self.pel].copy()

    def _com_err_raw(self):
        s = self.sim
        centre = 0.5 * (s.d.xpos[self.lf] + s.d.xpos[self.rf])
        return s.heading()[:2, :2].T @ (self._com() - centre)[:2]      # body frame, so any heading works

    def update(self, dt):
        if self.base is None:
            return
        s = self.sim
        H = s.heading()[:2, :2]; err = self._com_err_raw() - self.ref
        com = self._com()
        vel = (com - self.prev) / dt if self.prev is not None else np.zeros(3)
        self.prev = com
        self.com_vel = 0.9 * self.com_vel + 0.1 * vel
        # sagittal: COM ahead (+x) -> need ankle pitch to push COM back; lateral by roll
        vb = H.T @ self.com_vel[:2]
        ap = self.sign[0] * (self.kp[0] * err[0] + self.kd[0] * vb[0])
        ar = self.sign[1] * (self.kp[1] * err[1] + self.kd[1] * vb[1])
        for side in ("left", "right"):
            s.target[self.ids[f"{side}_ankle_pitch_joint"]] = self.base[f"{side}_ankle_pitch_joint"] + ap
            s.target[self.ids[f"{side}_ankle_roll_joint"]] = self.base[f"{side}_ankle_roll_joint"] + ar
        lo = s.m.actuator_ctrlrange[:, 0]; hi = s.m.actuator_ctrlrange[:, 1]
        for i in self.ids.values():
            s.target[i] = np.clip(s.target[i], lo[i], hi[i])


def stand_posture(sim):
    """Put the legs in the posture the walker hands over (for tests that skip walking) and balance there."""
    legs = sim.m.key("stand").qpos[7:19].copy()
    sim.target[:12] = legs; sim.d.qpos[7:19] = legs; sim.d.qpos[2] = sim.m.key("stand").qpos[2]; sim.d.qvel[:] = 0
    mujoco.mj_forward(sim.m, sim.d)
    sim.balancer = None; sim.step(150)
    sim.balancer = StandingBalancer(sim); sim.balancer.capture(); sim.step(300)
