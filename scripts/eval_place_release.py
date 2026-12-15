"""Place-release test: pick the bottle at the counter, carry it a few cm, place it, retreat. Reports whether it stands upright."""
import sys, json, numpy as np, mujoco
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop
from omni.perception.detector import RGBDPerception

def trial(cfg):
    rel, k = cfg; rng = np.random.default_rng(k)
    s = G1Sim(ENVIRONMENTS["kitchen_mission_far"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10.0
    qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]; s.d.qpos[qa:qa + 2] = [rng.uniform(0.38, 0.44), rng.uniform(-0.14, -0.09)]; mujoco.mj_forward(s.m, s.d)
    s.balancer = StandingBalancer(s); s.balancer.capture()
    perc = RGBDPerception(s); arm = RightArm(s, SafetyMonitor(s), tempo=1.5, waist_weight=0.5); arm.thumb_release = rel
    try:
        arm.ready(); b = [x for x in perc.detect()[0] if x.label == "blue_bottle"][0]
        if not arm.pick("bottle", b.centroid_world).ok: return "pick failed"
        arm.place("bottle", np.array([0.42 + rng.uniform(-0.02, 0.02), -0.02]), 0.70, slide_out=0.0); s.step(250)
        t = arm._tilt("bottle"); return "ok" if t < 20 else "tilt %d" % t
    except SafetyStop as e: return "safety"

if __name__ == "__main__":
    for rel in ([1, 1, 0], [1, 1, 1], [1, 1.4, 0], [1, 0.4, 0], [1, 1, -0.5]):
        with Pool(5) as p: r = p.map(trial, [(rel, k) for k in range(10)])
        print(rel, r.count("ok"), "/10", sorted(set(x for x in r if x != "ok")), flush=True)
