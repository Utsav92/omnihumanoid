"""Like eval_stops.py but the robot keeps standing with the walking policy (zero command) instead of handing over to the
model-based balancer, and must stay up for 4 s. Same random walks."""
import sys, numpy as np, mujoco
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.walker import Walker
from omni.control.policy_stand import stand_with_policy

def trial(cfg):
    policy, k = cfg; rng = np.random.default_rng(k)
    s = G1Sim(ENVIRONMENTS["kitchen_task"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10
    s.d.qpos[:2] = (-6, 3); mujoco.mj_forward(s.m, s.d); w = Walker(s, policy)
    cmd = np.array([rng.uniform(0.15, 0.8), rng.uniform(-0.1, 0.1), rng.uniform(-0.6, 0.6)])
    for _ in range(int(rng.uniform(1.5, 4.0) / 0.02)):
        w.step(cmd)
        if w.fallen: return "walking"
    for _ in range(100):
        w.step((0, 0, 0))
        if w.fallen: return "stopping"
    stand_with_policy(s, w, stop_secs=0.0, settle_secs=0.1); s.step(2000)
    return "ok" if s.d.qpos[2] > 0.7 else "standing"

if __name__ == "__main__":
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p: r = p.map(trial, [(sys.argv[1], k) for k in range(40)])
    print(sys.argv[1], "policy-stand", {x: r.count(x) for x in sorted(set(r))})
