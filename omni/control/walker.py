"""Runs the learned walking policy on the full G1: legs from the policy, shoulders swung with the gait, rest of the
upper body from sim.target. Softer leg gains are applied only while walking."""
from __future__ import annotations
import numpy as np
import mujoco
from stable_baselines3 import PPO
from . import gait as G

ACCEL = np.array([0.7, 0.5, 1.6])          # command ramp (m/s², m/s², rad/s²): start and stop like a person


class Walker:
    def __init__(self, sim, policy_path):
        self.s = sim
        self.policy = PPO.load(policy_path, device="cpu")
        self.human_clock = "human" in str(policy_path)      # policies trained with the speed-dependent gait cycle (gait.period); older ones use the fixed 0.9 s cycle
        self.pel = sim.m.body("pelvis").id
        self.kp0 = sim.m.actuator_gainprm[:G.LEG, 0].copy(); self.kd0 = -sim.m.actuator_biasprm[:G.LEG, 2].copy()
        self.stand = sim.m.key("stand").qpos[7:7 + sim.m.nu].copy()
        self.shoulder = [sim.idx["left_shoulder_pitch_joint"], sim.idx["right_shoulder_pitch_joint"]]
        self.hold = [False, False]           # (left, right): true while that hand carries something
        self.dt = G.DT
        self.cmd = np.zeros(3)
        self.reset()

    def reset(self):
        self.phase = 0.0; self.last_a = np.zeros(G.LEG); self.filt = np.zeros(G.LEG); self.cmd = np.zeros(3)
        self.engaged = 0.0                   # 0 = stiff standing gains, 1 = walking gains
        self.trim = np.zeros(G.LEG)          # ankle correction that lays the soles flat while stopping

    def _gains(self, x):
        self.engaged = x
        G.set_leg_gains(self.s.m, self.kp0 + (G.KP - self.kp0) * x, self.kd0 + (G.KD - self.kd0) * x)

    def step(self, cmd, hook=None):
        d = self.s.d
        cmd = np.clip(np.asarray(cmd, float), [-0.3, -G.VYMAX, -G.WMAX], [G.VMAX, G.VYMAX, G.WMAX])
        self.cmd = self.cmd + np.clip(cmd - self.cmd, -ACCEL * G.DT, ACCEL * G.DT)
        if not G.moving(cmd) and not G.moving(self.cmd): self.cmd = np.zeros(3)
        if self.engaged < 1.0: self._gains(min(1.0, self.engaged + G.DT / 0.5))
        obs = G.observation(d, self.pel, self.cmd, self.phase, d.qpos[7:19] - G.CROUCH, d.qvel[6:18], self.last_a)
        a, _ = self.policy.predict(obs, deterministic=True)
        a = np.clip(a, -1, 1)
        self.filt = G.SMOOTH * a + (1 - G.SMOOTH) * self.filt
        legs = G.CROUCH + G.ACT_SCALE * self.filt
        # ease from whatever posture the legs were in while the gains change over
        self.s.target[:G.LEG] = legs if self.engaged >= 1.0 else d.qpos[7:19] + (legs - d.qpos[7:19]) * self.engaged
        sw = G.arm_swing(self.cmd, self.phase)
        for k, i in enumerate(self.shoulder):
            if not self.hold[k]: self.s.target[i] = self.stand[i] + sw[k]
        self.s.target[:G.LEG] += self.trim
        for _ in range(10):
            self.s.d.ctrl[:] = self.s.target
            mujoco.mj_step(self.s.m, self.s.d)
        if G.moving(self.cmd): self.phase = (self.phase + G.DT / (G.period(self.cmd) if self.human_clock else G.PERIOD)) % 1.0
        self.last_a = a
        if hook: hook()

    def release(self, secs=0.4, hook=None):
        """Hand the legs to the stiff standing gains without a jolt: choose targets that give the same joint torques
        the soft gains were holding, so nothing moves at the switch."""
        d = self.s.d; tau = np.zeros(G.LEG); n = 10
        feet = [self.s.m.body(f).id for f in ("left_ankle_roll_link", "right_ankle_roll_link")]
        for _ in range(100):        # stand under the policy (it keeps balancing) while the ankles lay the soles flat
            H = self.s.heading()[:2, :2]
            for foot, pitch, roll in zip(feet, (4, 10), (5, 11)):
                up = H.T @ d.xmat[foot].reshape(3, 3)[:2, 2]
                self.trim[pitch] = np.clip(self.trim[pitch] - 0.05 * up[0], -0.3, 0.3)
                self.trim[roll] = np.clip(self.trim[roll] + 0.05 * up[1], -0.3, 0.3)
            self.step(np.zeros(3), hook=hook)
        for _ in range(n):
            self.step(np.zeros(3), hook=hook); tau += d.actuator_force[:G.LEG] / n
        q = d.qpos[7:7 + G.LEG].copy()
        self._gains(0.0)
        self.s.target[:G.LEG] = q + tau / self.kp0
        for _ in range(int(secs / self.s.m.opt.timestep) // 10):
            for _ in range(10):
                d.ctrl[:] = self.s.target; mujoco.mj_step(self.s.m, d)
            if hook: hook()
        self.trim[:] = 0

    def pose(self):
        d = self.s.d; R = d.xmat[self.pel].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        return d.qpos[:2].copy(), float(yaw)

    @property
    def fallen(self):
        return self.s.d.qpos[2] < 0.55
