"""G1 wrapper: sensor acquisition + low-level actuation with timestamps."""
from __future__ import annotations
import numpy as np
import mujoco


class G1Sim:
    def __init__(self, spec_builder, render_hw=(240, 320)):
        from .scene import build_spec
        self.spec = build_spec(spec_builder)
        self.m = self.spec.compile()
        self.d = mujoco.MjData(self.m)
        self.h, self.w = render_hw
        self._renderer = None
        self.act_names = [self.m.actuator(i).name for i in range(self.m.nu)]
        self.act_joint = [self.m.actuator_trnid[i, 0] for i in range(self.m.nu)]
        self.act_qadr = np.array([self.m.jnt_qposadr[j] for j in self.act_joint])
        self.act_vadr = np.array([self.m.jnt_dofadr[j] for j in self.act_joint])
        self.idx = {n: i for i, n in enumerate(self.act_names)}
        self.balancer = None
        self.on_step = None
        self.reset()

    # ---- lifecycle
    def reset(self):
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        self.d.ctrl[:] = self.d.qpos[self.act_qadr]
        mujoco.mj_forward(self.m, self.d)
        self.target = self.d.ctrl.copy()
        if self.balancer is not None:
            self.balancer.prev = None; self.balancer.capture()

    def joints(self, side: str, part: str = "arm"):
        key = {"arm": ("shoulder", "elbow", "wrist"), "hand": ("hand",), "leg": ("hip", "knee", "ankle"),
               "waist": ("waist",)}[part]
        pre = "" if part == "waist" else side + "_"
        return [i for i, n in enumerate(self.act_names) if n.startswith(pre) and any(k in n for k in key)]

    def step(self, n=1):
        for k in range(n):
            if self.balancer is not None and k % 5 == 0:
                self.balancer.update(5 * self.m.opt.timestep)
            self.d.ctrl[:] = self.target
            mujoco.mj_step(self.m, self.d)
            if self.on_step is not None: self.on_step()

    def heading(self) -> np.ndarray:
        """Rotation about z from the world frame into the direction the pelvis faces."""
        R = self.d.xmat[self.m.body("pelvis").id].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0]); c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    @property
    def time(self):
        return float(self.d.time)

    # ---- sensing
    def body_pos(self, name):
        return self.d.xpos[self.m.body(name).id].copy()

    def site_pos(self, name):
        return self.d.site_xpos[self.m.site(name).id].copy()

    def sensor(self, name):
        s = self.m.sensor(name)
        a, n = int(np.ravel(s.adr)[0]), int(np.ravel(s.dim)[0])
        return self.d.sensordata[a:a + n].copy()

    def proprio(self):
        d, m = self.d, self.m
        com = self.d.subtree_com[m.body("pelvis").id].copy()
        feet = [self.sensor("left_foot_touch")[0], self.sensor("right_foot_touch")[0]]
        return dict(
            t=self.time, qpos=d.qpos[self.act_qadr].copy(), qvel=d.qvel[self.act_vadr].copy(),
            torque=d.actuator_force.copy(), pelvis_quat=d.qpos[3:7].copy(), pelvis_pos=d.qpos[:3].copy(),
            com=com, foot_contact=np.array(feet) > 1.0,
            imu_gyro=self.sensor("imu-pelvis-angular-velocity"), imu_acc=self.sensor("imu-pelvis-linear-acceleration"),
            wrist_force=np.concatenate([self.sensor("left_wrist_force"), self.sensor("right_wrist_force")]),
            wrist_torque=np.concatenate([self.sensor("left_wrist_torque"), self.sensor("right_wrist_torque")]),
        )

    def render(self, cam: str, depth=False):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, self.h, self.w)
        r = self._renderer
        r.update_scene(self.d, cam)
        if depth:
            r.enable_depth_rendering()
            out = r.render().copy(); r.disable_depth_rendering()
            return out
        return r.render().copy()
