"""Cube grasp success under realistic errors: stance ±3 cm, camera ±8 mm, either hand. Usage: standoff values."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop

def trial(cfg):
    standoff, dz, side, k = cfg; rng = np.random.default_rng(k); obj = "box_red" if side == "right" else "box_red2"
    s = G1Sim(ENVIRONMENTS["kitchen_task"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10
    s.d.joint("bottle_free").qpos[:3] = [3, 3, 0.1]; p = s.body_pos(obj)
    s.d.qpos[:2] = np.array([0.0, 0.21]) + rng.uniform(-0.03, 0.03, 2); mujoco.mj_forward(s.m, s.d)
    s.balancer = StandingBalancer(s); s.balancer.capture(); s.step(300)
    arm = RightArm(s, SafetyMonitor(s), side=side, tempo=2.0, waist_weight=0.5)
    try:
        h = s.site_pos(side + "_grasp"); arm.cart([[h[0], h[1], 1.0]], 0.12); arm.ready()
        p = s.body_pos(obj) + np.r_[rng.uniform(-0.008, 0.008, 2), 0]; p[2] = 0.73 + dz
        r = arm.pick(obj, p, lift=0.12, target_force=15.0, offset=np.array([-0.004, 0.012, 0.0]) * arm.fl, standoff=standoff)
        return cfg, r.ok, r.reason
    except SafetyStop as e: return cfg, False, str(e)

if __name__ == "__main__":
    cfgs = [(so, dz, side, k) for so in (0.12, 0.155) for dz in (0.0, 0.012) for side in ("right", "left") for k in range(6)]
    with Pool(5) as p: res = p.map(trial, cfgs)
    for so in (0.12, 0.155):
        for dz in (0.0, 0.012):
            r = [x for x in res if x[0][:2] == (so, dz)]
            print(f"standoff {so} dz {dz}: {sum(x[1] for x in r)}/{len(r)}", sorted({x[2] for x in r if not x[1]}))
