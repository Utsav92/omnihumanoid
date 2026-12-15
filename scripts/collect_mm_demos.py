"""Multimodal expert demonstrations: RGB, depth, tactile (simulated), wrist F/T, proprioception, object tokens, language id."""
import sys, time, numpy as np, mujoco, cv2
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.skills.manipulation import RightArm
from omni.perception.detector import RGBDPerception

HAND = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
LABELS = ["blue_bottle", "red_object", "green_object"]
seed, n = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed)
s = G1Sim(kitchen); s.balancer = StandingBalancer(s); s.reset(); perc = RGBDPerception(s)
qa = s.m.jnt_qposadr[s.m.joint("bottle_free").id]
E = []; t0 = time.time(); tries = 0
while len(E) < n:
    tries += 1; s.reset(); s.d.qpos[qa:qa + 2] = [rng.uniform(0.34, 0.46), rng.uniform(-0.19, -0.06)]; mujoco.mj_forward(s.m, s.d)
    arm = RightArm(s, None); arm.ready()
    dets, rgb0, _ = perc.detect(); b = [d for d in dets if d.label == "blue_bottle"]
    if not b: continue
    obj = b[0].centroid_world.copy(); tokens = np.zeros((4, 5), np.float32)
    for i, d in enumerate(dets[:4]): tokens[i, LABELS.index(d.label)] = 1; tokens[i, 3:5] = d.centroid_world[:2]; 
    def hook():
        rgb = s.render("head_rgb"); dep = np.nan_to_num(s.render("head_rgb", depth=True), nan=0.0)
        _, per = arm.hand_contacts("bottle")
        tact = np.array([per.get(h + "_link", 0.0) for h in HAND], np.float32)
        return dict(rgb=cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA), depth=cv2.resize(np.clip(dep, 0, 3), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float16),
                    tactile=tact, wrench=np.r_[s.sensor("right_wrist_force"), s.sensor("right_wrist_torque")].astype(np.float32),
                    q=s.d.qpos[arm.ik.qadr].astype(np.float32))
    arm.trace = [np.r_[s.site_pos("right_grasp"), 0.0]]; arm.obs_hook = hook; arm.obs_log = [hook()]
    r = arm.pick("bottle", obj)
    if r.ok and len(arm.obs_log) == len(arm.trace):
        E.append(dict(obj=obj, traj=np.array(arm.trace), tokens=tokens, obs=arm.obs_log))
        if len(E) % 20 == 0: print(len(E), tries, f"{time.time()-t0:.0f}s", flush=True)
import pickle; pickle.dump(E, open(f"data/mmdemos_{seed}.pkl", "wb"))
