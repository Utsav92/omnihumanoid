"""Counterfactual grasp selection: world-model MPC vs nominal hand-tuned vs random offset, identical scenes."""
import json, sys, numpy as np, mujoco, torch
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.skills.manipulation import RightArm, SafetyStop
from omni.worldmodel.outcome import OutcomeWorldModel, choose_grasp
torch.set_num_threads(2)
N = int(sys.argv[1]); wm = OutcomeWorldModel.load("runs/outcome_wm.pt")
s = G1Sim(kitchen); s.balancer = StandingBalancer(s); s.reset(); qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]
res = {k: [] for k in ("world_model", "nominal", "random")}; pred = []
for i in range(N):
    rng = np.random.default_rng(9000 + i); x, y = rng.uniform(0.34, 0.46), rng.uniform(-0.19, -0.06)
    fr = rng.uniform(0.5, 1.6); mass = rng.uniform(0.3, 0.9); rand_off = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.03)])
    for k in res:
        s.reset(); s.d.qpos[qa:qa + 2] = [x, y]; s.m.geom_friction[s.m.geom("bottle_body").id, 0] = fr
        bid = s.m.body("bottle").id; s.m.body_inertia[bid] *= mass / s.m.body_mass[bid]; s.m.body_mass[bid] = mass; mujoco.mj_forward(s.m, s.d)
        if k == "world_model": off, tab = choose_grasp(wm, np.array([x, y]), rng=np.random.default_rng(i)); pred.append(tab[0]["p_success"])
        elif k == "nominal": off = np.array([0.0, 0.0])
        else: off = rand_off
        arm = RightArm(s, None); arm.ready(); o0 = s.body_pos("bottle").copy()
        try:
            r = arm.pick("bottle", o0, offset=np.array([off[0], off[1] - 0.01, 0.0])); s.step(150); ok = r.ok and s.body_pos("bottle")[2] - o0[2] > 0.05
        except SafetyStop: ok = False
        res[k].append(int(ok))
def wil(v):
    n = len(v); p = np.mean(v); z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [round(float(c - h), 3), round(float(c + h), 3)]
out = {k: dict(success=float(np.mean(v)), n=len(v), wilson95=wil(v)) for k, v in res.items()}
out["world_model_mean_predicted_success_of_chosen"] = float(np.mean(pred))
json.dump(out, open("results/grasp_planning.json", "w"), indent=1); print(json.dumps(out, indent=1))
