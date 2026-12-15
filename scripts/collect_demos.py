"""Record scripted-expert pick demonstrations executed in simulation (successful episodes only)."""
import sys, time, numpy as np, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.skills.manipulation import RightArm
from omni.perception.detector import RGBDPerception

seed, n = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed)
s = G1Sim(kitchen); s.balancer = StandingBalancer(s); s.reset(); perc = RGBDPerception(s)
qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]
E = []; t0 = time.time(); tries = 0
while len(E) < n:
    tries += 1; s.reset()
    s.d.qpos[qa:qa + 2] = [rng.uniform(0.34, 0.46), rng.uniform(-0.19, -0.06)]; mujoco.mj_forward(s.m, s.d)
    arm = RightArm(s, None); arm.ready()
    dets, _, _ = perc.detect(); b = [d for d in dets if d.label == "blue_bottle"]
    if not b: continue
    obj = b[0].centroid_world.copy(); arm.trace = [np.r_[s.site_pos("right_grasp"), 0.0, 0.0]]
    arm.noise = 0.004 if rng.random() < 0.8 else 0.0; arm.noise_rng = rng; arm._walk[:] = 0; arm.plan_trace = [np.r_[s.site_pos("right_grasp"), 0.0]]
    r = arm.pick("bottle", obj)
    if r.ok and len(arm.plan_trace) == len(arm.trace): E.append(dict(obj=obj, traj=np.array(arm.trace), plan=np.array(arm.plan_trace)))
    if len(E) % 20 == 0 and r.ok:
        np.save(f"data/tdart_{seed}.npy", np.array(E, dtype=object), allow_pickle=True); print(len(E), tries, f"{time.time()-t0:.0f}s", flush=True)
np.save(f"data/tdart_{seed}.npy", np.array(E, dtype=object), allow_pickle=True)
