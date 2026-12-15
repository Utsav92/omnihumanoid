"""Closed-loop comparison on identical randomized object poses: scripted expert vs BC vs ACT vs Diffusion."""
import sys, json, time, numpy as np, torch, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop
from omni.perception.detector import RGBDPerception
from omni.policies.models import POLICIES, Norm, Runner
torch.set_num_threads(2)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
s = G1Sim(kitchen); s.balancer = StandingBalancer(s); perc = RGBDPerception(s)
qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]
runners = {}
KINDS = sys.argv[2:] or ["bc", "act", "diffusion"]
for k in KINDS:
    ck = torch.load(f"runs/policy_{k}.pt", weights_only=False); m = POLICIES[k](); m.load_state_dict(ck["state"]); m.eval()
    nr = Norm(); nr.__dict__.update(ck["norm"]); runners[k] = Runner(m, nr)
res = {k: [] for k in ["scripted", *runners]}; lat = {k: [] for k in runners}
for i in range(N):
    rng = np.random.default_rng(5000 + i); pos = [rng.uniform(0.34, 0.46), rng.uniform(-0.19, -0.06)]
    for name in res:
        s.reset(); s.d.qpos[qa:qa + 2] = pos; mujoco.mj_forward(s.m, s.d)
        sm = SafetyMonitor(s); arm = RightArm(s, sm); arm.ready()
        dets, _, _ = perc.detect(); b = [d for d in dets if d.label == "blue_bottle"]
        if not b: res[name].append(0); continue
        obj = b[0].centroid_world.copy(); z0 = s.body_pos("bottle")[2]
        try:
            if name == "scripted": arm.pick("bottle", obj)
            else:
                t = time.time(); runners[name].run(arm, obj); lat[name].append((time.time() - t))
            s.step(150); ok = s.body_pos("bottle")[2] - z0 > 0.05 and not sm.estop
        except SafetyStop: ok = False
        res[name].append(int(ok))
    print(i, {k: int(np.sum(v)) for k, v in res.items()}, flush=True)
def ci(v):  # Wilson 95%
    n = len(v); p = np.mean(v); z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]
out = {k: dict(success=float(np.mean(v)), n=len(v), wilson95=ci(v)) for k, v in res.items()}
# per-call inference latency of the networks alone
for k, r in runners.items():
    o = np.zeros(3), np.array([0.4, -0.1, 0.8]), 0.0, 0.0; t = time.time()
    for _ in range(50): r.chunk(*o)
    out[k]["policy_inference_ms"] = (time.time() - t) / 50 * 1000
json.dump(out, open("results/policy_comparison_tactile_" + "_".join(KINDS) + ".json", "w"), indent=1); print(json.dumps(out, indent=1))
