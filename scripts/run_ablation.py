"""Controlled comparison of system variants under identical randomized episodes and disturbances. Writes results/ablation.json."""
import argparse, json, os, time, numpy as np, mujoco, torch
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop, GRASP_OFFSET
from omni.perception.detector import RGBDPerception
from omni.tasks.pick_place import build_pick_place
from omni.recovery.agent import RecoveryAgent
from omni.worldmodel.outcome import OutcomeWorldModel, choose_grasp
torch.set_num_threads(1)

CONFIGS = {   # name -> dict of switches
    "A_scripted_openloop": dict(percept=False, wm=False, recovery=False, tactile=True, depth=True),
    "C_perception_wm":     dict(percept=True, wm=True, recovery=False, tactile=True, depth=True),
    "E_full":              dict(percept=True, wm=True, recovery=True, tactile=True, depth=True),
    "E_no_world_model":    dict(percept=True, wm=False, recovery=True, tactile=True, depth=True),
    "E_no_recovery":       dict(percept=True, wm=True, recovery=False, tactile=True, depth=True),
    "E_no_tactile":        dict(percept=True, wm=True, recovery=True, tactile=False, depth=True),
    "E_no_depth":          dict(percept=True, wm=True, recovery=True, tactile=True, depth=False),
}
CONDITIONS = ["clean", "nudge", "slippery_heavy", "camera_degraded"]
_S = {}

def _env():
    if "s" not in _S:
        s = G1Sim(kitchen); s.balancer = StandingBalancer(s); s.reset(); _S.update(s=s, perc=RGBDPerception(s), wm=OutcomeWorldModel.load("runs/outcome_wm.pt"))
    return _S["s"], _S["perc"], _S["wm"]

def episode(job):
    cfg_name, cond, seed = job; cfg = CONFIGS[cfg_name]; s, perc, wm = _env(); rng = np.random.default_rng(seed)
    s.reset(); qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]; x, y = rng.uniform(0.35, 0.45), rng.uniform(-0.18, -0.07)
    s.d.qpos[qa:qa + 2] = [x, y]; gid = s.m.geom("bottle_body").id; bid = s.m.body("bottle").id
    fr, mass = rng.uniform(0.8, 1.4), rng.uniform(0.3, 0.7)
    if cond == "slippery_heavy": fr, mass = rng.uniform(0.5, 0.7), rng.uniform(0.6, 0.9)
    s.m.geom_friction[gid, 0] = fr; s.m.body_inertia[bid] *= mass / s.m.body_mass[bid]; s.m.body_mass[bid] = mass; mujoco.mj_forward(s.m, s.d)
    perc.use_depth = cfg["depth"]; perc.degrade = 0.5 if cond == "camera_degraded" else 0.0
    sm = SafetyMonitor(s); arm = RightArm(s, sm); agent = RecoveryAgent(s, arm, perc, wm if cfg["wm"] else None, np.random.default_rng(seed)) if cfg["recovery"] else None
    runner, state = build_pick_place(s, arm, perc, use_recovery=cfg["recovery"], agent=agent)
    orig_pick = arm.pick; fired = []
    def pick(obj, pos, *a, **k):
        if cond == "nudge" and not fired: fired.append(1); s.d.qpos[qa:qa + 2] += [0.0, 0.04]; mujoco.mj_forward(s.m, s.d)
        if not cfg["percept"]: pos = np.array([0.40, -0.12, 0.785])           # open-loop: assumes the nominal object location
        off = k.pop("offset", None)
        if off is None and cfg["wm"]:
            o, _ = choose_grasp(wm, np.asarray(pos)[:2], rng=np.random.default_rng(seed)); off = np.array([o[0], o[1] - 0.01, 0.0])
        return orig_pick(obj, pos, *a, offset=off, tactile=cfg["tactile"], **k)
    arm.pick = pick
    if not cfg["percept"]:
        state["target"] = np.array([0.40, -0.12, 0.785]); runner.nodes = [n for n in runner.nodes if n.name != "locate"]
    t0 = time.time()
    try: ok = runner.run()
    except SafetyStop: ok = False
    except Exception as e:
        import traceback; traceback.print_exc(); ok = False
    rec = agent.stats() if agent else dict(failures=runner.failures, recovered=0, mean_time_to_recovery=None)
    invalid = (not bool(np.isfinite(s.d.qpos).all())) or float(np.abs(s.d.qvel).max()) > 1e3
    return dict(invalid=bool(invalid), config=cfg_name, cond=cond, seed=seed, success=bool(ok), failures=runner.failures, sim_time=float(s.time), collisions=len(sm.violations), recovery=rec)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    jobs = [(c, cond, 7000 + i) for c in CONFIGS for cond in CONDITIONS for i in range(a.n)]
    t0 = time.time()
    with Pool(a.workers) as p: res = p.map(episode, jobs, chunksize=2)
    json.dump(res, open("results/ablation_raw.json", "w")); print(len(res), "episodes", f"{time.time()-t0:.0f}s")
