"""Independent supervisory safety layer. Sits between every controller (scripted, learned or LLM-derived)
and the actuators. It never trusts upstream: it clips/rejects."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SafetyConfig:
    max_joint_speed: float = 3.0          # rad/s command slew limit
    max_wrist_force: float = 120.0        # N, supervisory stop
    min_pelvis_height: float = 0.55       # m, fall detection
    max_com_error: float = 0.12           # m, balance limit relative to support centre
    workspace_x: tuple = (-0.3, 0.9)      # arm targets must stay inside this box
    workspace_y: tuple = (-0.8, 0.8)
    workspace_z: tuple = (0.2, 1.5)


@dataclass
class SafetyMonitor:
    sim: object
    cfg: SafetyConfig = field(default_factory=SafetyConfig)
    estop: bool = False
    reason: str = ""
    violations: list = field(default_factory=list)
    clipped: int = 0

    def trip(self, why):
        if not self.estop:
            self.estop, self.reason = True, why
            self.violations.append((self.sim.time, why))

    def reset(self):
        self.estop, self.reason = False, ""

    def check_target_point(self, p) -> bool:
        c = self.cfg
        p = np.asarray(p, float).copy(); p[:2] -= self.sim.d.qpos[:2]; tw = getattr(self.sim, 'twist_ref', 0.0); Rz = np.array([[np.cos(tw), -np.sin(tw), 0], [np.sin(tw), np.cos(tw), 0], [0, 0, 1.0]]); p = (self.sim.heading() @ Rz).T @ p      # reach is judged relative to the robot's base, not the world origin
        ok = (c.workspace_x[0] <= p[0] <= c.workspace_x[1] and c.workspace_y[0] <= p[1] <= c.workspace_y[1]
              and c.workspace_z[0] <= p[2] <= c.workspace_z[1])
        if not ok:
            self.violations.append((self.sim.time, f"workspace reject {np.round(p, 2).tolist()}"))
        return ok

    def filter_command(self, target: np.ndarray, dt: float) -> np.ndarray:
        """Clip to actuator ctrl range and slew-limit relative to current joint positions."""
        s = self.sim
        lo, hi = s.m.actuator_ctrlrange[:, 0], s.m.actuator_ctrlrange[:, 1]
        cur = s.d.qpos[s.act_qadr]
        out = np.clip(target, lo, hi)
        lim = self.cfg.max_joint_speed * max(dt, 1e-3) * 25  # allow tracking lag of ~25 control ticks
        out = np.clip(out, cur - lim, cur + lim)
        self.clipped += int(np.any(out != target))
        return out

    def monitor(self):
        s, c = self.sim, self.cfg
        if s.d.qpos[2] < c.min_pelvis_height:
            self.trip("fall detected (pelvis height)")
        if s.balancer is not None:
            err = float(np.linalg.norm(s.balancer._com_err_raw() - s.balancer.ref))
            if err > c.max_com_error:
                self.trip(f"balance limit exceeded ({err:.3f} m > {c.max_com_error} m)")
        f = np.linalg.norm(s.sensor("right_wrist_force")); g = np.linalg.norm(s.sensor("left_wrist_force"))
        if max(f, g) > c.max_wrist_force:
            self.trip(f"contact force limit ({max(f, g):.0f} N)")
        return not self.estop
