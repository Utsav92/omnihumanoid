"""Run randomized pick-and-place episodes and write measured results to JSON (no fabricated numbers)."""
import argparse, json, time, os
import numpy as np
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm
from omni.perception.detector import RGBDPerception
from omni.tasks.pick_place import build_pick_place
import mujoco


def episode(seed, recovery=True, disturb=None):
    rng = np.random.default_rng(seed)
    s = G1Sim(kitchen); s.balancer = StandingBalancer(s); s.reset()
    # randomize bottle position (reachable region), mass and friction
    bj = s.m.joint("bottle_free"); qa = s.m.jnt_qposadr[bj.id]
    x, y = rng.uniform(0.36, 0.44), rng.uniform(-0.17, -0.08)
    s.d.qpos[qa:qa + 2] = [x, y]
    gid = s.m.geom("bottle_body").id
    s.m.geom_friction[gid, 0] = rng.uniform(0.8, 1.5)
    bid = s.m.body("bottle").id; newm = rng.uniform(0.3, 0.7)
    s.m.body_inertia[bid] *= newm / s.m.body_mass[bid]; s.m.body_mass[bid] = newm
    mujoco.mj_forward(s.m, s.d)
    sm = SafetyMonitor(s); arm = RightArm(s, sm); perc = RGBDPerception(s)
    runner, state = build_pick_place(s, arm, perc, use_recovery=recovery)
    if disturb == "nudge":      # object is moved between observation and grasp
        orig = arm.pick; fired = []
        def nudged(obj, pos, *a, **k):
            if not fired:   # disturbance happens once: object moved after it was observed
                fired.append(1); s.d.qpos[qa:qa + 2] += [0.0, 0.04]; mujoco.mj_forward(s.m, s.d)
            return orig(obj, pos, *a, **k)
        arm.pick = nudged
    t0 = time.time()
    ok = runner.run()
    ep = dict(seed=seed, success=bool(ok), status=runner.status, failures=runner.failures, recoveries=runner.recoveries,
              sim_time=s.time, wall=time.time() - t0, violations=len(sm.violations),
              events=[(round(e.t, 2), e.kind, e.node, e.detail) for e in runner.events],
              localisation_err_mm=None if state["target"] is None else float(
                  np.linalg.norm(state["target"][:2] - np.array([x, y])) * 1000))
    return ep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--recovery", type=int, default=1)
    ap.add_argument("--disturb", default=None); ap.add_argument("--out", default="results/pp.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    eps = [episode(1000 + i, bool(a.recovery), a.disturb) for i in range(a.n)]
    succ = [e["success"] for e in eps]
    summ = dict(n=a.n, recovery=bool(a.recovery), disturb=a.disturb, success_rate=float(np.mean(succ)),
                mean_failures=float(np.mean([e["failures"] for e in eps])),
                mean_sim_time=float(np.mean([e["sim_time"] for e in eps])))
    json.dump(dict(summary=summ, episodes=eps), open(a.out, "w"), indent=1)
    print(json.dumps(summ))
    for e in eps:
        if not e["success"]: print("FAIL", e["seed"], e["events"][-3:])
