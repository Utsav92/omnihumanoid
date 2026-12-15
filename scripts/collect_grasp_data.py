"""Collect grasp-interaction data for the world model. Each trial: random object pose/mass/friction, a candidate grasp
offset (what the planner would choose), execution in MuJoCo, measured outcome."""
import sys, time, numpy as np, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.skills.manipulation import RightArm, SafetyStop

import os
FOCUS = bool(int(os.environ.get('FOCUS', '0')))


def trial(s, rng):
    s.reset()
    qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]
    x, y = rng.uniform(0.34, 0.46), rng.uniform(-0.19, -0.06)
    s.d.qpos[qa:qa+2] = [x, y]
    gid = s.m.geom("bottle_body").id; fr = rng.uniform(0.5, 1.6); s.m.geom_friction[gid, 0] = fr
    bid = s.m.body("bottle").id; mass = rng.uniform(0.3, 0.9)
    if "m0" not in s.__dict__: s.m0 = float(s.m.body_mass[bid])
    s.m.body_inertia[bid] *= mass / s.m.body_mass[bid]; s.m.body_mass[bid] = mass
    mujoco.mj_forward(s.m, s.d)
    off = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.03), 0.0])   # candidate grasp offset vs. true centre
    if FOCUS and rng.random() < 0.6: off = np.array([rng.normal(0, 0.015), rng.normal(0, 0.012), 0.0])   # targeted exploration near the promising region
    off[0] += 0.0
    arm = RightArm(s, None)
    arm.ready()
    obj0 = s.body_pos("bottle").copy()
    try:
        r = arm.pick("bottle", obj0, offset=off + np.array([0, -0.01, 0]))
        s.step(150)
        held = bool(s.body_pos("bottle")[2] - obj0[2] > 0.05)
        tot, per = arm.hand_contacts("bottle")
        slip = float(np.linalg.norm(s.body_pos("bottle")[:2] - obj0[:2]))
        out = dict(ok=float(r.ok and held), knocked=float(r.reason.startswith("object displaced")),
                   force=float(r.data.get("force", 0.0)) if r.data else 0.0, slip=slip,
                   dz=float(s.body_pos("bottle")[2] - obj0[2]), fell=0.0)
    except SafetyStop:
        out = dict(ok=0.0, knocked=0.0, force=0.0, slip=0.0, dz=0.0, fell=1.0)
    feat = np.array([obj0[0], obj0[1], off[0], off[1], mass, fr])
    return feat, out

if __name__ == "__main__":
    seed, n = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed)
    s = G1Sim(kitchen); s.balancer = StandingBalancer(s); s.reset()
    F, Y = [], []; t0 = time.time()
    for i in range(n):
        f, o = trial(s, rng)
        if not np.isfinite(list(o.values())).all() or abs(o['dz']) > 1.0 or o['slip'] > 5: continue   # numerical blow-up: discard
        F.append(f); Y.append([o["ok"], o["knocked"], o["force"], o["slip"], o["dz"], o["fell"]])
        if (i + 1) % 20 == 0:
            np.savez(f"data/grasp_{seed}.npz", X=np.array(F), Y=np.array(Y))
            print(i + 1, "succ", np.mean(np.array(Y)[:, 0]), f"{time.time()-t0:.0f}s", flush=True)
    np.savez(f"data/grasp_{seed}.npz", X=np.array(F), Y=np.array(Y))
