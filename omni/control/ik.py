"""Damped-least-squares inverse kinematics for a G1 arm (position + optional orientation)."""
from __future__ import annotations
import numpy as np
import mujoco


class ArmIK:
    def __init__(self, sim, side: str, use_waist: bool = False, waist_weight: float = 0.25):
        self.sim, self.side = sim, side
        self.site = sim.m.site(f"{side}_grasp").id
        names = sim.joints(side, "arm") + (sim.joints(side, "waist") if use_waist else [])
        self.act = names
        self.qadr = sim.act_qadr[names]
        self.vadr = sim.act_vadr[names]
        self.lo = sim.m.actuator_ctrlrange[names, 0]
        self.hi = sim.m.actuator_ctrlrange[names, 1]
        self.scratch = mujoco.MjData(sim.m)
        # soft operating limits tighter than hardware for the waist (keeps COM close to support)
        for k, a in enumerate(names):
            if 'waist_yaw' in sim.act_names[a]: self.lo[k], self.hi[k] = -0.5, 0.5
            if 'waist_roll' in sim.act_names[a]: self.lo[k], self.hi[k] = -0.12, 0.12
            if 'waist_pitch' in sim.act_names[a]: self.lo[k], self.hi[k] = -0.1, 0.35
        # cost on joint use: waist is expensive so the arm does most of the reaching
        self.w = np.array([1.0 if 'waist' not in sim.act_names[i] else waist_weight for i in names])

    def solve(self, pos, R=None, iters=200, tol=2e-3, rot_weight=0.5, margin=0.02, q_init=None, q_ref=None, mu=0.03):
        """Returns (joint targets for self.act, position error m, ok flag). Respects joint limits."""
        m, d = self.sim.m, self.scratch
        d.qpos[:] = self.sim.d.qpos; d.qvel[:] = 0
        q = d.qpos[self.qadr].copy() if q_init is None else np.asarray(q_init, float).copy()
        J = np.zeros((6, m.nv))
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.site]
            e = np.zeros(6); e[:3] = pos - p
            if R is not None:
                Rc = d.site_xmat[self.site].reshape(3, 3)
                Re = R @ Rc.T
                rv = np.zeros(3); mujoco.mju_quat2Vel(rv, _mat2quat(Re), 1.0)
                e[3:] = rv * rot_weight
            if np.linalg.norm(e[:3]) < tol and (R is None or np.linalg.norm(e[3:]) < 0.05):
                break
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.vstack([jp, jr * rot_weight])[:, self.vadr]
            if R is None: J, e = J[:3], e[:3]
            lam = 0.05
            Jw = J * self.w
            if q_ref is not None:  # posture prior: extra rows pulling joints toward q_ref (resolves redundancy)
                Ja = np.vstack([Jw, np.sqrt(mu) * np.diag(self.w)]); ea = np.concatenate([e, np.sqrt(mu) * (q_ref - q)])
                dq = self.w * np.linalg.solve(Ja.T @ Ja + lam**2 * np.eye(Ja.shape[1]), Ja.T @ ea)
            else:
                dq = self.w * (Jw.T @ np.linalg.solve(Jw @ Jw.T + lam**2 * np.eye(J.shape[0]), e))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo + margin, self.hi - margin)
        d.qpos[self.qadr] = q; mujoco.mj_kinematics(m, d)
        err = float(np.linalg.norm(pos - d.site_xpos[self.site]))
        return q, err, err < max(tol * 2, 5e-3)


def _mat2quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.reshape(9)); return q
