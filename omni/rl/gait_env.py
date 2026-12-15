"""G1 walking with real footsteps: velocity commands, clocked stance/swing, penalties for sliding and shaking."""
from __future__ import annotations
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from ..sim.scene import build_spec
from ..control import gait as G


class G1GaitEnv(gym.Env):
    def __init__(self, seed=0, max_steps=1000, push=True, randomize=True):
        self.m = build_spec(None, hands=True).compile(); self.d = mujoco.MjData(self.m); m = self.m
        self.rng = np.random.default_rng(seed); self.max_steps = max_steps; self.push = push; self.randomize = randomize
        G.set_leg_gains(m, G.KP, G.KD)
        self.q0 = m.key("stand").qpos.copy(); self.arm0 = self.q0[7:7 + m.nu].copy()
        self.lo, self.hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        self.pel = m.body("pelvis").id; self.torso = m.body("torso_link").id
        self.feet = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
        self.floor = m.geom("floor").id; self.mass0 = m.body_mass.copy(); self.f0 = m.geom_friction.copy()
        idx = {m.actuator(i).name: i for i in range(m.nu)}
        self.shoulder = [idx["left_shoulder_pitch_joint"], idx["right_shoulder_pitch_joint"]]
        self.arms = [[i for n, i in idx.items() if n.startswith(side + "_") and any(k in n for k in ("shoulder", "elbow", "wrist"))] for side in ("left", "right")]
        self.wrists = [m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id]
        self.waist = [idx["waist_yaw_joint"], idx["waist_pitch_joint"]]
        self.observation_space = spaces.Box(-np.inf, np.inf, (G.N_OBS,), np.float32)
        self.action_space = spaces.Box(-1, 1, (G.LEG,), np.float32)
        self.reset()

    def _command(self):
        r = self.rng.random(); u = self.rng.uniform
        if r < 0.12: return np.zeros(3)                                          # stand
        if r < 0.30:                                                             # small corrections near a table
            c = np.array([u(-0.2, 0.2), u(-0.15, 0.15), u(-0.3, 0.3)]); c *= self.rng.random(3) < 0.7
            return c if G.moving(c) else np.array([0.1, 0, 0])
        if r < 0.40: return np.array([0, 0, u(0.25, G.WMAX) * self.rng.choice([-1, 1])])   # turn on the spot
        if r < 0.75: return np.array([u(0.4, G.VMAX), 0, u(-0.4, 0.4)])                    # normal walking
        return np.array([u(-0.3, G.VMAX), u(-G.VYMAX, G.VYMAX), u(-G.WMAX, G.WMAX)])

    def reset(self, seed=None, options=None):
        m, d = self.m, self.d
        mujoco.mj_resetDataKeyframe(m, d, 0)
        m.body_mass[:] = self.mass0; m.geom_friction[:] = self.f0
        self.carry = [None, None]
        if self.randomize:
            m.geom_friction[self.floor, 0] = self.rng.uniform(0.6, 1.1)
            m.body_mass[self.torso] += self.rng.uniform(-1.0, 2.0)
            for k in range(2):                               # either arm (or both) held out with something in the hand
                if self.rng.random() < 0.6:
                    m.body_mass[self.wrists[k]] += self.rng.uniform(0.2, 1.3)
                    j = self.arms[k]; self.carry[k] = np.clip(self.arm0[j] + self.rng.normal(0, 0.4, len(j)), self.lo[j], self.hi[j])
        self.steps = 0; self.phase = float(self.rng.random()); self.last_a = np.zeros(G.LEG); self.prev_a = np.zeros(G.LEG)
        self.filt = np.zeros(G.LEG); self.cmd = self._command()
        d.qpos[7:19] = G.CROUCH + self.rng.normal(0, 0.03, G.LEG); d.qpos[2] -= 0.015
        d.qvel[:6] = self.rng.normal(0, 0.05, 6)
        mujoco.mj_forward(m, d)
        self.target = self.arm0.copy(); self.target[:G.LEG] = G.CROUCH
        for k in range(2):
            if self.carry[k] is not None: self.target[self.arms[k]] = self.carry[k]
        if self.randomize: self.target[self.waist] += self.rng.normal(0, 0.05, 2)
        d.ctrl[:] = np.clip(self.target, self.lo, self.hi)
        return self._obs(), {}

    def _obs(self):
        d = self.d
        return G.observation(d, self.pel, self.cmd, self.phase, d.qpos[7:19] - G.CROUCH, d.qvel[6:18], self.last_a)

    def _contacts(self):
        c = np.zeros(2, bool); m, d = self.m, self.d
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if g1 == self.floor or g2 == self.floor:
                b = m.geom_bodyid[g2 if g1 == self.floor else g1]
                if b == self.feet[0]: c[0] = True
                elif b == self.feet[1]: c[1] = True
        return c

    def step(self, a):
        a = np.clip(a, -1, 1); d = self.d
        self.filt = G.SMOOTH * a + (1 - G.SMOOTH) * self.filt
        self.target[:G.LEG] = G.CROUCH + G.ACT_SCALE * self.filt
        sw = G.arm_swing(self.cmd, self.phase)
        for k, i in enumerate(self.shoulder):
            if self.carry[k] is None: self.target[i] = self.arm0[i] + sw[k]
        d.ctrl[:] = np.clip(self.target, self.lo, self.hi)
        if self.push and self.rng.random() < 0.004: d.xfrc_applied[self.pel, :2] = self.rng.normal(0, 50, 2)
        before = d.xpos[self.feet].copy()
        for k in range(10):
            mujoco.mj_step(self.m, d)
            if k == 2: d.xfrc_applied[:] = 0
        self.steps += 1
        if G.moving(self.cmd): self.phase = (self.phase + G.DT / G.period(self.cmd)) % 1.0

        cmd = self.cmd; R = d.xmat[self.pel].reshape(3, 3)
        v = R.T @ d.qvel[:3]; w = d.qvel[3:6]; grav = R.T @ np.array([0, 0, -1.0])
        contact = self._contacts()
        fv = (d.xpos[self.feet] - before) / G.DT; fz = d.xpos[self.feet][:, 2]
        walking = G.moving(cmd)
        # tracking: the tolerance tightens for slow commands, so standing still never counts as walking slowly
        ev = float(np.sum((v[:2] - cmd[:2]) ** 2)); ew = float((w[2] - cmd[2]) ** 2)
        track_v = np.exp(-ev / np.clip(0.25 * np.sum(cmd[:2] ** 2) + 0.012, 0.012, 0.12))
        track_w = np.exp(-ew / np.clip(0.25 * cmd[2] ** 2 + 0.006, 0.006, 0.15))      # tight when no turn is commanded: the walker must hold its heading
        lp = G.leg_phases(self.phase)
        want = (lp < G.STANCE) if walking else np.array([True, True])
        r_contact = float(np.mean(contact == want))
        lift = 0.0
        if walking:
            for k in range(2):
                if lp[k] >= G.STANCE:
                    zt = G.ANKLE_H + G.CLEARANCE * np.sin(np.pi * (lp[k] - G.STANCE) / (1 - G.STANCE))
                    lift += (fz[k] - zt) ** 2
        slip = float(sum(np.sum(fv[k, :2] ** 2) for k in range(2) if contact[k]))
        q = d.qpos[7:19]; splay = float(np.sum(q[[1, 2, 7, 8]] ** 2))
        flat = 0.0                                                      # keep the soles parallel to the floor
        for k in range(2): flat += float(1 - d.xmat[self.feet[k]].reshape(3, 3)[2, 2])
        sep = float((R.T @ (d.xpos[self.feet[0]] - d.xpos[self.feet[1]]))[1])
        # standing still while told to walk must lose: pay for progress and for really lifting the swing foot
        progress = step_up = 0.0
        if walking:
            want_v = np.array([cmd[0], cmd[1], 0.4 * cmd[2]]); got = np.array([v[0], v[1], 0.4 * w[2]])
            progress = float(np.clip(got @ want_v / (want_v @ want_v + 1e-9), -1.0, 1.0))
            for k in range(2):
                air = not contact[k]
                if lp[k] >= G.STANCE: step_up += min(max(fz[k] - G.ANKLE_H, 0.0) / G.CLEARANCE, 1.0) if air else -0.5
                elif air: step_up -= 0.3
            r_contact = 2.0 * r_contact - 1.0
        r = (2.0 * track_v + (1.3 if walking else 1.0) * track_w + 1.0 * r_contact + 1.5 * progress + 1.0 * step_up + 0.4
             - 2.0 * v[2] ** 2 - 3.0 * float(np.sum(w[:2] ** 2)) - 60.0 * float(np.sum(grav[:2] ** 2)) - 25.0 * (v[1] - cmd[1]) ** 2
             - 25.0 * (d.qpos[2] - 0.755) ** 2 - 40.0 * lift - 1.0 * slip - 0.6 * splay - (6.0 if walking else 30.0) * flat
             - 8.0 * max(0.0, 0.17 - sep)
             - 0.03 * float(np.sum((a - self.last_a) ** 2)) - 0.015 * float(np.sum((a - 2 * self.last_a + self.prev_a) ** 2))
             - 2e-5 * float(np.sum(d.actuator_force[:G.LEG] ** 2)) - 1e-7 * float(np.sum(d.qacc[6:18] ** 2)))
        if not walking:
            r -= 1.0 * float(np.sum((q - G.CROUCH) ** 2)) + 0.05 * float(np.sum(np.abs(d.qvel[6:18])))
        self.prev_a = self.last_a.copy(); self.last_a = a.copy()
        fell = bool(d.qpos[2] < 0.55 or R[2, 2] < 0.7)
        if self.rng.random() < G.DT / 3.5:                              # change command mid-walk, very often to a stop
            self.cmd = np.zeros(3) if G.moving(self.cmd) and self.rng.random() < 0.45 else self._command()
        return self._obs(), float(max(r, 0.0) * 0.5 - (5.0 if fell else 0.0)), fell, self.steps >= self.max_steps, {}
