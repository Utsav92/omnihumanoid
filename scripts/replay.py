"""Replay a --record npz from carry_pair.py with a close tracking camera (the recorded motion is unchanged; only the camera and caption differ)."""
import argparse, sys, cv2, numpy as np, mujoco
from omni.sim.envs import ENVIRONMENTS
from omni.sim.robot import G1Sim
ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("out"); ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720); ap.add_argument("--label", default=""); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--result", default="")
a = ap.parse_args(); d = np.load(a.npz, allow_pickle=True)
from omni.sim.envs import add_plate_locator
loc = d["locator"] if "locator" in d.files and len(d["locator"]) else None
def env_fn(spec):
    ENVIRONMENTS["kitchen_task2"](spec)
    if loc is not None: add_plate_locator(spec, [float(v) for v in loc])
    if "blocator" in d.files and len(d["blocator"]):
        from omni.sim.envs import add_bottle_locator; b = d["blocator"]; add_bottle_locator(spec, [float(b[0]), float(b[1])], float(b[2]), float(b[3]))
s = G1Sim(env_fn, render_hw=(120, 160)); s.reset(); s.m.opt.cone = 1
s.m.body_pos[s.m.body("table").id][:2] = d["table"]; mujoco.mj_forward(s.m, s.d)
r = mujoco.Renderer(s.m, a.h, a.w); cam = mujoco.MjvCamera(); cam.distance = 2.3; cam.azimuth = 50; cam.elevation = -18
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (a.w, a.h)); look = None; ok = bool(d["success"]); status = d["status"]
for i, q in enumerate(d["qpos"]):
    if i % a.stride: continue
    s.d.qpos[:] = q; mujoco.mj_forward(s.m, s.d); tgt = np.array([q[0], q[1], 0.85]); look = tgt if look is None else look + 0.08 * (tgt - look)
    cam.lookat[:] = look; r.update_scene(s.d, cam); f = r.render()[:, :, ::-1].copy()
    cv2.rectangle(f, (0, 0), (a.w, 44), (0, 0, 0), -1); cv2.putText(f, f"{a.label}   t={i * 0.04:5.1f}s   {status[i]}", (12, 30), 0, 0.8, (255, 255, 255), 2)
    cv2.putText(f, a.result or ("RESULT: " + ("both delivered" if ok else "FAILED")), (a.w - 420, 30), 0, 0.8, (80, 255, 80) if ok else (80, 80, 255), 2); vw.write(f)
vw.release()
