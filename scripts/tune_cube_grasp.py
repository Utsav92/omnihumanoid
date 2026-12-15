"""Sweep the side-grasp offset for a 6 cm cube (right hand; the left mirrors it)."""
import itertools, numpy as np, mujoco
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop

def trial(off):
    s = G1Sim(ENVIRONMENTS["kitchen_task"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10
    s.d.joint("bottle_free").qpos[:3] = [3, 3, 0.1]; p = s.body_pos("box_red")
    s.d.qpos[:2] = [0.0, p[1] + 0.13]; mujoco.mj_forward(s.m, s.d)
    s.balancer = StandingBalancer(s); s.balancer.capture(); s.step(300)
    arm = RightArm(s, SafetyMonitor(s), tempo=2.0, waist_weight=0.5)
    try:
        arm.ready(); p = s.body_pos("box_red")
        r = arm.pick("box_red", p, lift=0.12, target_force=15.0, offset=off)
        if not r.ok: return off, False, 0, 0.0
        arm.set_hand(arm.thumb, 1.0, 1.0); arm.cart([arm.home + [0.05, 0, -0.03] + np.r_[s.d.qpos[:2], 0]], 0.08); s.step(500)
        tot, per = arm.hand_contacts("box_red")
        return off, bool(s.body_pos("box_red")[2] > 0.8), len(per), round(tot, 1)
    except SafetyStop: return off, False, -1, 0.0

if __name__ == "__main__":
    offs = [(dx, dy, dz) for dx, dy, dz in itertools.product((-0.015, 0.0, 0.02), (-0.025, -0.01, 0.01, 0.025), (0.0, 0.015))]
    with Pool(4) as p: res = p.map(trial, offs)
    for r in sorted(res, key=lambda r: (not r[1], -r[2], -r[3]))[:8]: print(r)
    print("held:", sum(r[1] for r in res), "of", len(res))
