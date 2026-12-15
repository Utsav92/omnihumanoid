"""Both red cubes from one stance, under stance (±3 cm) and camera (±8 mm) errors. Compares ways of doing it."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.balance import stand_posture
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop

def pick(s, rng, side, obj, standoff, offy):
    arm = RightArm(s, SafetyMonitor(s), side=side, tempo=2.0, waist_weight=0.5)
    h = s.site_pos(side + "_grasp"); arm.cart([[h[0], h[1], 1.0]], 0.12); arm.ready()
    p = s.body_pos(obj) + np.r_[rng.uniform(-0.008, 0.008, 2), 0]; p[2] = 0.73
    r = arm.pick(obj, p, lift=0.12, target_force=15.0, offset=np.array([-0.004, offy, 0.0]) * arm.fl, standoff=standoff, max_shift=0.035)
    if not r.ok: return f"{side}: {r.reason}"
    arm.set_hand(arm.thumb, 1.0, 1.0); base = np.r_[s.d.qpos[:2], 0]; arm.cart([arm.home + [0.05, 0, -0.03] + base], 0.08)
    q = s.target[arm.ik.act].copy(); q[7:] = 0.0; arm.joint_move(q, 1.0)

def trial(cfg):
    label, first, standoff, offy_l, k = cfg; rng = np.random.default_rng(k)
    s = G1Sim(ENVIRONMENTS["kitchen_task"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10
    s.d.joint("bottle_free").qpos[:3] = [3, 3, 0.1]
    s.d.qpos[:2] = np.array([0.0, 0.21]) + rng.uniform(-0.03, 0.03, 2); mujoco.mj_forward(s.m, s.d)
    stand_posture(s)
    order = [("right", "box_red", 0.012), ("left", "box_red2", offy_l)]
    if first == "left": order.reverse()
    try:
        for side, obj, offy in order:
            err = pick(s, rng, side, obj, standoff, offy)
            if err: return label, err
        s.step(500); held = sum(s.body_pos(n)[2] > 0.8 for n in ("box_red", "box_red2"))
        return label, "ok" if held == 2 else "dropped"
    except SafetyStop as e: return label, str(e)

VARIANTS = [("right first", "right", 0.12, 0.012), ("left first", "left", 0.12, 0.012), ("left first, wide", "left", 0.16, 0.012),
            ("right first, wide", "right", 0.16, 0.012), ("left first, offy 0", "left", 0.14, 0.0), ("right first, offy 0", "right", 0.14, 0.0)]

if __name__ == "__main__":
    with Pool(6) as p: res = p.map(trial, [(*v, k) for v in VARIANTS for k in range(8)])
    for v in VARIANTS:
        r = [x[1] for x in res if x[0] == v[0]]
        print(f"{v[0]:22s} {r.count('ok')}/{len(r)}", {x for x in r if x != "ok"})
