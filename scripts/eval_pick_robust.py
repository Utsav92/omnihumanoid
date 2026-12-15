"""How much stopping error can the pick tolerate? Pick after a real walker handover, with a given heading / position error."""
import sys, json, numpy as np, mujoco
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.walker import Walker
from omni.tasks.mission import settle_standing
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop
from omni.perception.detector import RGBDPerception

def trial(cfg):
    policy, yaw, off, k, tempo = cfg; rng = np.random.default_rng(k)
    s = G1Sim(ENVIRONMENTS["kitchen_mission"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10.0
    d = s.d; qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]
    d.qpos[0], d.qpos[1] = 0.0 + rng.uniform(-off, off), 0.0 + rng.uniform(-off, off)
    y = yaw * rng.choice([-1, 1]); d.qpos[3:7] = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
    d.qpos[qa:qa + 2] = [rng.uniform(0.38, 0.44), rng.uniform(-0.14, -0.09)]; mujoco.mj_forward(s.m, d)
    w = Walker(s, policy); settle_standing(s, w)
    perc = RGBDPerception(s); arm = RightArm(s, SafetyMonitor(s), tempo=tempo, waist_weight=0.5)
    try:
        if not arm.ready().ok: return "ready"
        b = [x for x in perc.detect()[0] if x.label == "blue_bottle"]
        if not b: return "no detection"
        r = arm.pick("bottle", b[0].centroid_world); s.step(100)
        return "ok" if r.ok and s.body_pos("bottle")[2] > 0.84 else r.reason
    except SafetyStop as e: return "safety: " + str(e)

if __name__ == "__main__":
    pol, tempo = sys.argv[1], float(sys.argv[2]); n = 8
    for yaw, off in ((0.0, 0.0), (0.1, 0.0), (0.0, 0.03), (0.1, 0.03)):
        with Pool(5) as p: r = p.map(trial, [(pol, yaw, off, k, tempo) for k in range(n)])
        print(f"yaw {yaw} pos err {off}: {r.count('ok')}/{n}", {x: r.count(x) for x in sorted(set(r)) if x != 'ok'}, flush=True)
