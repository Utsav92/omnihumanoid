"""G1 locomotion environment (legs learned with PPO, upper body held at the standing posture).
Velocity-command tracking with a gait-phase clock. 50 Hz policy, 500 Hz physics."""
from __future__ import annotations
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from ..sim.scene import build_spec

LEG = 12


class G1WalkEnv(gym.Env):
    def __init__(self, seed=0, max_steps=1000, cmd_range=(0.6, 0.3, 0.8), push=True, lin_only=False, hands=False, randomize=False):
        self.hands = hands; self.randomize = randomize
        self.spec = build_spec(None, hands=hands)
        self.m = self.spec.compile(); self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.dec = 10; self.dt = self.dec * self.m.opt.timestep
        self.max_steps = max_steps; self.cmd_range = cmd_range; self.push = push
        self.q0 = self.m.key("stand").qpos.copy(); self.m0_torso = float(self.m.body_mass[self.m.body("torso_link").id]); self.f0 = self.m.geom_friction[self.m.geom("floor").id].copy()
        self.default = self.q0[7:7 + self.m.nu].copy()
        self.lo, self.hi = self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1]
        self.lf, self.rf = self.m.body("left_ankle_roll_link").id, self.m.body("right_ankle_roll_link").id
        self.floor = self.m.geom("floor").id
        self.pel = self.m.body("pelvis").id
        self.foot_geoms = {self.lf: [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.lf and self.m.geom_contype[g]],
                           self.rf: [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.rf and self.m.geom_contype[g]]}
        self.act_scale = 0.3
        self.period = 0.8
        n_obs = 3 + 3 + 3 + LEG + LEG + LEG + 2
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1, 1, (LEG,), np.float32)
        self.reset_state()

    def reset_state(self):
        self.steps = 0; self.phase = 0.0; self.last_a = np.zeros(LEG); self.cmd = np.zeros(3)
        self.air = np.zeros(2); self.prev_contact = np.ones(2, bool)

    def _contacts(self):
        c = np.zeros(2, bool)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            g1, g2 = con.geom1, con.geom2
            for k, b in enumerate((self.lf, self.rf)):
                if (g1 == self.floor and g2 in self.foot_geoms[b]) or (g2 == self.floor and g1 in self.foot_geoms[b]):
                    c[k] = True
        return c

    def _obs(self):
        d = self.d
        R = d.xmat[self.pel].reshape(3, 3)
        grav = R.T @ np.array([0, 0, -1.0])
        gyro = R.T @ d.qvel[3:6] if False else d.qvel[3:6]
        qj = d.qpos[7:7 + LEG] - self.default[:LEG]
        qd = d.qvel[6:6 + LEG]
        ph = 2 * np.pi * self.phase
        return np.concatenate([gyro * 0.25, grav, self.cmd * [2, 2, 0.25], qj, qd * 0.05, self.last_a,
                               [np.sin(ph), np.cos(ph)]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        if self.randomize:   # domain randomisation: floor friction, torso payload
            self.m.geom_friction[self.floor, 0] = self.f0[0] * self.rng.uniform(0.6, 1.2)
            self.m.body_mass[self.m.body("torso_link").id] = self.m0_torso + self.rng.uniform(-1.0, 3.0)
        self.reset_state()
        self.d.qpos[7:7 + self.m.nu] += self.rng.normal(0, 0.02, self.m.nu)
        self.d.qvel[:6] = self.rng.normal(0, 0.05, 6)
        mujoco.mj_forward(self.m, self.d)
        vx = self.rng.uniform(-0.2, self.cmd_range[0]); vy = self.rng.uniform(-self.cmd_range[1], self.cmd_range[1])
        wz = self.rng.uniform(-self.cmd_range[2], self.cmd_range[2])
        if self.rng.random() < 0.15: vx = vy = wz = 0.0       # standing episodes
        self.cmd = np.array([vx, vy, wz])
        self.target = self.default.copy(); self.d.ctrl[:] = self.target
        return self._obs(), {}

    def step(self, a):
        a = np.clip(a, -1, 1)
        self.target[:LEG] = self.default[:LEG] + self.act_scale * a
        self.d.ctrl[:] = np.clip(self.target, self.lo, self.hi)
        if self.push and self.rng.random() < 0.004:                   # random shove
            self.d.xfrc_applied[self.pel, :2] = self.rng.normal(0, 60, 2)
        for k in range(self.dec):
            mujoco.mj_step(self.m, self.d)
            if k == 2: self.d.xfrc_applied[:] = 0
        self.steps += 1; self.phase = (self.phase + self.dt / self.period) % 1.0
        d = self.d
        R = d.xmat[self.pel].reshape(3, 3)
        vel_b = R.T @ d.qvel[:3]; wz = d.qvel[5]
        contact = self._contacts()
        # gait clock: left stance first half, right stance second half (when commanded to move)
        moving = np.linalg.norm(self.cmd) > 0.05
        stance_l = self.phase < 0.5
        want = np.array([stance_l, not stance_l]) if moving else np.array([True, True])
        r_gait = float(np.mean(contact == want))
        e_v = np.sum((vel_b[:2] - self.cmd[:2]) ** 2); e_w = (wz - self.cmd[2]) ** 2
        r_vel = np.exp(-25 * e_v) + 0.7 * np.exp(-25 * e_w)       # sharp: standing still while commanded to walk must not score well
        up = R[2, 2]
        r_up = up
        h = d.qpos[2]; r_h = np.exp(-100 * (h - 0.79) ** 2)
        r_act = -0.01 * np.sum((a - self.last_a) ** 2)
        r_tau = -1e-5 * np.sum(d.actuator_force[:LEG] ** 2)
        feet_sep = abs(d.xpos[self.lf][1] - d.xpos[self.rf][1]); r_sep = -2.0 * max(0.0, 0.18 - feet_sep)
        # feet must lift when moving: clearance bonus during swing
        zl, zr = d.xpos[self.lf][2], d.xpos[self.rf][2]
        swing_h = 0.0
        if moving:
            swing_h = (zr - 0.035 if stance_l else zl - 0.035)
            swing_h = np.clip(swing_h, 0, 0.08) * 10
        reward = 2.0 * r_vel + 0.5 * r_gait + 0.5 * r_up + 0.5 * r_h + 0.3 * swing_h + r_act + r_tau + r_sep
        self.last_a = a.copy()
        fell = d.qpos[2] < 0.55 or up < 0.6
        trunc = self.steps >= self.max_steps
        info = dict(vel=vel_b[:2].copy(), cmd=self.cmd.copy(), wz=wz)
        return self._obs(), float(reward - (10.0 if fell else 0.0)), bool(fell), bool(trunc), info
