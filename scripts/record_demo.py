"""Record one perception-driven pick-and-place episode: third-person view | head camera with detections | depth."""
import sys, numpy as np, cv2, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm
from omni.perception.detector import RGBDPerception
from omni.tasks.pick_place import build_pick_place

out = sys.argv[1] if len(sys.argv) > 1 else "results/demo.mp4"
s = G1Sim(kitchen, render_hw=(360, 480)); s.balancer = StandingBalancer(s); s.reset()
sm = SafetyMonitor(s)
perc = RGBDPerception(s, hw=(360, 480))
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1440, 360))
rend = mujoco.Renderer(s.m, 360, 480)
cam = mujoco.MjvCamera(); cam.lookat[:] = [0.3, -0.1, 0.85]; cam.distance = 2.0; cam.azimuth = 135; cam.elevation = -18
last_det = []; status = ["starting"]

class Rec:
    n = 0
    def maybe_record(self):
        Rec.n += 1
        if Rec.n % 7: return         # ~30 fps at 5-step ticks of 2 ms
        rend.update_scene(s.d, cam); tp = rend.render()[:, :, ::-1].copy()
        rgb = s.render("head_rgb")[:, :, ::-1].copy()
        for d in last_det:
            cv2.rectangle(rgb, d.bbox[:2], d.bbox[2:], (0, 255, 0), 2); cv2.putText(rgb, f"{d.label} {d.confidence:.2f}", (d.bbox[0], max(d.bbox[1]-4, 10)), 0, 0.45, (0, 255, 0), 1)
        dep = s.render("head_rgb", depth=True); dep = np.nan_to_num(dep, nan=0)
        dv = cv2.applyColorMap((255 - np.clip(dep / 2.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        cv2.putText(tp, f"t={s.time:5.1f}s  {status[0]}", (10, 22), 0, 0.6, (255, 255, 255), 2)
        vw.write(np.hstack([tp, rgb, dv]))

arm = RightArm(s, sm, recorder=Rec())
runner, state = build_pick_place(s, arm, perc)
# wrap perception so the overlay shows the latest real detections
orig = perc.detect
def det():
    r = orig(); last_det[:] = r[0]; return r
perc.detect = det
for node in runner.nodes:
    f = node.skill
    node.skill = (lambda f=f, n=node.name: (status.__setitem__(0, n), f())[1])
ok = runner.run(); vw.release()
print("success" if ok else "failed", runner.status, f"{s.time:.1f}s sim", out)
