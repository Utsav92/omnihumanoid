"""Ablation: BC trained and run with the contact-force observation zeroed (same demos, same fixed harness)."""
import glob, json, sys, numpy as np, torch, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop
from omni.perception.detector import RGBDPerception
from omni.policies.models import POLICIES, Norm, Runner, make_dataset, train
torch.set_num_threads(2)
demos = []
for f in sorted(glob.glob("data/tdart_*.npy")): demos += list(np.load(f, allow_pickle=True))
O, A = make_dataset(demos); O[:, 9] = 0.0
m, nrm, hist = train("bc", O, A, epochs=40); m.eval()
class R0(Runner):
    def chunk(self, hand, obj, grip, force=0.0): return super().chunk(hand, obj, grip, 0.0)
run = R0(m, nrm)
s = G1Sim(kitchen); s.balancer = StandingBalancer(s); perc = RGBDPerception(s); qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]; res = []
for i in range(20):
    rng = np.random.default_rng(5000 + i); s.reset(); s.d.qpos[qa:qa + 2] = [rng.uniform(0.34, 0.46), rng.uniform(-0.19, -0.06)]; mujoco.mj_forward(s.m, s.d)
    sm = SafetyMonitor(s); arm = RightArm(s, sm); arm.ready(); obj = [d for d in perc.detect()[0] if d.label == "blue_bottle"][0].centroid_world.copy(); z0 = s.body_pos("bottle")[2]
    try: run.run(arm, obj); s.step(150); ok = s.body_pos("bottle")[2] - z0 > 0.05 and not sm.estop
    except SafetyStop: ok = False
    res.append(int(ok)); print(i, sum(res), flush=True)
json.dump(dict(success=float(np.mean(res)), n=len(res), val=hist[-1]["val"]), open("results/bc_no_tactile.json", "w")); print("BC without tactile:", sum(res), "/", len(res))
