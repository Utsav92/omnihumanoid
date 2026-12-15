"""The multi-object delivery: walk to the counter, take the bottle to the second table, come back for two red cubes
(one in each hand), deliver them, then fetch the green cube. Walking is the learned policy; reaching and grasping are
inverse kinematics guided by the head camera (not learned)."""
import sys, json, argparse, numpy as np, cv2, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.walker import Walker
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop
from omni.perception.detector import RGBDPerception
from omni.memory.spatial import SpatialMemory
from omni.tasks.mission import MissionLog, make_map, walk_to, settle_standing

ap = argparse.ArgumentParser(); ap.add_argument("--policy", required=True); ap.add_argument("--video"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--teleport", action="store_true", help="debug the arm work: place the robot at each spot instead of walking")
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
s = G1Sim(ENVIRONMENTS["kitchen_task"], render_hw=(240, 320)); s.reset()
s.d.qpos[0] = -1.4 + rng.uniform(-0.1, 0.1); s.d.qpos[1] = rng.uniform(-0.15, 0.15); mujoco.mj_forward(s.m, s.d)
s.m.opt.cone = 1; s.m.opt.impratio = 10.0                       # elliptic friction: a gripped object must not creep
walker = Walker(s, a.policy); perc = RGBDPerception(s); mem = SpatialMemory(); log = MissionLog()
make_map(mem, s, ["crate"], inflate=0.35); make_map(mem, s, ["counter"], inflate=0.18); make_map(mem, s, ["table"], inflate=0.12)

# ---------------------------------------------------------------- recording and step counting
vw = rend = None; cam = mujoco.MjvCamera(); cam.distance = 3.3; cam.azimuth = 40; cam.elevation = -32; cam.lookat[:] = [-0.2, -0.55, 0.65]
if a.video:
    vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 360)); rend = mujoco.Renderer(s.m, 360, 480)
next_t = [0.0]; status = ["start"]; steps = []; air = [False, False]
feet = [s.m.body("left_ankle_roll_link").id, s.m.body("right_ankle_roll_link").id]
def frame():
    for j, b in enumerate(feet):                                 # a step: a foot is lifted 2.5 cm and put down again
        z = s.d.xpos[b][2]
        if z > 0.06: air[j] = True
        elif air[j] and z < 0.045: air[j] = False; steps.append(status[0])
    if vw is None or s.time < next_t[0]: return
    next_t[0] += 0.04                                            # one frame per 40 ms of simulated time: real time
    rend.update_scene(s.d, cam); tp = rend.render()[:, :, ::-1].copy(); hd = cv2.resize(s.render("head_rgb")[:, :, ::-1], (480, 360))
    cv2.putText(tp, f"t={s.time:5.1f}s  {status[0]}", (8, 22), 0, 0.6, (255, 255, 255), 2); vw.write(np.hstack([tp, hd]))
s.on_step = frame
_step = walker.step
def step_rec(cmd, **k): _step(cmd, **k); frame()
walker.step = step_rec; walker.frame = frame

# ---------------------------------------------------------------- building blocks
class Failed(RuntimeError): pass
held = []
grip = {}                                        # hand orientation at each grasp, relative to the robot's heading

def go(name, goal, yaw, carrying, watch=None):
    """Walk to a standing pose. `watch` refines the goal from the camera on the way, so there is no correction afterwards."""
    status[0] = name; goal = np.array(goal, float)
    if s.balancer is not None: s.balancer = None; walker.reset()
    def cb():
        if watch and int(s.time / 0.02) % 25 == 0 and np.linalg.norm(s.d.qpos[:2] - goal) < 1.0:
            g = watch()
            if g is not None and np.linalg.norm(g - goal) < 0.25: goal[:] = g
        return False
    t0 = s.time; n0 = len(steps)
    if a.teleport:
        old, H0 = s.d.qpos[:3].copy(), s.heading()
        s.d.qpos[:2] = watch() if watch and watch() is not None else goal
        s.d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]; s.d.qvel[:6] = 0; mujoco.mj_forward(s.m, s.d)
        T = s.heading() @ H0.T
        for obj in held:                                            # keep what is in the hands in the hands
            j = s.d.joint(f"{obj}_free"); j.qpos[:3] = T @ (j.qpos[:3] - old) + s.d.qpos[:3]; q = np.zeros(4); dq = np.zeros(4)
            mujoco.mju_mat2Quat(dq, T.reshape(9)); mujoco.mju_mulQuat(q, dq, j.qpos[3:7]); j.qpos[3:7] = q; j.qvel[:] = 0
        mujoco.mj_forward(s.m, s.d)
        from omni.control.balance import stand_posture
        stand_posture(s); return
    kw = dict(obstacles_cb=cb, max_time=30, vmax=0.55 if carrying else 0.8, wmax=0.8)
    if name == "carry green cube to table 2":       # no room to turn right at the counter's edge: step back first
        for _ in range(60): walker.step((-0.2, 0.0, 0.0))
    if np.cos(walker.pose()[1] - FACE) > 0.8:       # leaving table 2: step back before turning, as a person would
        for _ in range(60): walker.step((-0.2, 0.0, 0.0))
    if n0 and abs(yaw) < 0.1:                       # heading for the counter: line up short of it, then walk straight in
        walk_to(s, walker, goal - [0.3, 0.0], yaw, mem, log, pos_tol=0.12, yaw_tol=0.2, **kw)
    ok = walk_to(s, walker, goal, yaw, mem, log, pos_tol=0.08, yaw_tol=0.12, **kw)
    if not ok: raise Failed(f"{name}: did not arrive")
    log.add(s.time, "pose", f"arrived: yaw {walker.pose()[1]:.2f} pos {np.round(s.d.qpos[:3],3).tolist()}")
    settle_standing(s, walker)
    log.add(s.time, "pose", f"settled: yaw {walker.pose()[1]:.2f} pos {np.round(s.d.qpos[:3],3).tolist()}")
    log.add(s.time, "walk", f"{name}: {len(steps) - n0} steps, {s.time - t0:.1f} s")

def find(label, near):
    seen = [d for d in perc.detect()[0] if d.label == label and np.linalg.norm(d.centroid_world[:2] - near) < 0.15]
    return max(seen, key=lambda d: d.pixels).centroid_world if seen else None

def arm(side, waist=True): return RightArm(s, SafetyMonitor(s), side=side, tempo=2.0, waist_weight=0.5, use_waist=waist)

def pick(side, label, near, name, waist=True, force=15.0):
    status[0] = f"pick {name} ({side} hand)"; hand = arm(side, waist)
    h = s.site_pos(side + "_grasp"); hand.cart([[h[0], h[1], 1.0]], 0.12)        # lift beside the hip before reaching over
    hand.ready()
    for attempt in range(3):                    # on a miss: open the hand, back off, look again
        p = find(label, near if attempt == 0 else s.body_pos(name)[:2])
        if p is None: raise Failed(f"{name}: not seen by the camera")
        offset = None
        if name.startswith("box"):          # camera bias on the cubes, then the grip point tested in scripts/test_grasp_robust.py
            p = np.array([p[0] + 0.009, p[1] - 0.006, 0.73]); offset = np.array([-0.004, 0.012, 0.0]) * hand.fl
        r = hand.pick(name, p, lift=0.12, target_force=force, offset=offset, max_shift=0.03 if offset is None else 0.035)
        log.add(s.time, "pick", f"{name} try {attempt + 1}: {r.ok} {r.reason}")
        if r.ok: break
        hand.set_hand(hand.thumb, 0.0, 1.0)
        h = s.site_pos(side + "_grasp"); back = hand.H @ np.array([-0.04, -0.08, 0.0]) * 1.0 if side == "right" else hand.H @ np.array([-0.04, 0.08, 0.0])
        hand.cart([h + back, [h[0] + back[0], h[1] + back[1], 1.0]], 0.08)
    if not r.ok: raise Failed(f"{name}: {r.reason}")
    hand.set_hand(hand.thumb, 1.0, 1.0)                         # firm grip for carrying
    grip[name] = hand.H.T @ s.d.site(side + "_grasp").xmat.reshape(3, 3)
    pos = s.d.qpos[:2]; hand.cart([hand.H @ (hand.home + [0.05, 0.0, -0.03]) + [pos[0], pos[1], 0]], 0.08)
    q = s.target[hand.ik.act].copy()
    if waist: q[7:] = 0.0; hand.joint_move(q, 1.0)             # stand up straight before walking
    walker.hold[0 if side == "left" else 1] = True; held.append(name)

def place(side, name, xy, half):
    status[0] = f"place {name}"; hand = arm(side)
    hand.ik.w[7:] = 0.25
    hand.R = hand.H @ grip[name]          # hold it as it was picked up, so it goes down upright
    up = s.site_pos(side + "_grasp"); hand.cart([[up[0], up[1], max(up[2], 1.02)]], 0.1)      # over whatever is on the table
    top = float(s.body_pos("table")[2]) + 0.35; box = name.startswith("box")
    if box:      # aim by where the cube actually sits in the fingers, and never press it into the table
        h = float(s.body_pos(name)[2] - s.site_pos(side + "_grasp")[2])
        hand.place(name, xy, top, half=half - h - 0.008, press=0.0, slide_out=0.04)
    else:        # level the bottle over its spot: rotate the hand by however far the bottle leans
        at = np.array([xy[0], xy[1], top + half + 0.05]); hand.cart([[xy[0], xy[1], max(s.site_pos(side + "_grasp")[2], at[2])], at], 0.06)
        for _ in range(3):
            axis = s.d.xmat[s.m.body(name).id].reshape(3, 3)[:, 2]; v = np.cross(axis, [0, 0, 1.0]); n = np.linalg.norm(v)
            if n < 0.03: break
            q = np.zeros(4); Rc = np.zeros(9); mujoco.mju_axisAngle2Quat(q, v / n, float(np.arcsin(min(n, 1.0)))); mujoco.mju_quat2Mat(Rc, q)
            hand.R = Rc.reshape(3, 3) @ s.d.site(side + "_grasp").xmat.reshape(3, 3)
            for _ in range(25): hand.cart([at], 0.05)
            s.step(100)
        hand.place(name, xy, top, half=half)
    log.add(s.time, "release", f"{name} {hand.dbg}")
    up = s.site_pos(side + "_grasp"); base = np.array([s.d.qpos[0], s.d.qpos[1], 0.0])
    hand.cart([[up[0], up[1], 1.04], hand.H @ (hand.home * [0.6, 0.85, 1.0]) + base + [0, 0, 0.04]], 0.1)   # back close to the body
    walker.hold[0 if side == "left" else 1] = False; held.remove(name)
    rest = s.m.key("stand").qpos[s.act_qadr][hand.ik.act].copy(); rest[1] += 0.18 if side == "left" else -0.18; hand.joint_move(rest, 2.0)     # arm back to the side, clear of the hip
    log.add(s.time, "place", f"{name} at {np.round(s.body_pos(name), 2).tolist()}")
    log.add(s.time, "check", " ".join(f"{n}:{np.round(s.body_pos(n), 2).tolist()} zaxis {np.round(s.d.xmat[s.m.body(n).id].reshape(3, 3)[2], 2).tolist()}" for n in drop))

def on_table(name, xy, half):
    b = s.body_pos(name); up = s.d.xmat[s.m.body(name).id].reshape(3, 3)[2]
    lean = up[2] if name == "bottle" else np.max(np.abs(up))      # a cube may rest on any face
    tilt = float(np.degrees(np.arccos(np.clip(lean, -1, 1))))
    return bool(abs(b[2] - (s.body_pos("table")[2] + 0.35 + half)) < 0.04 and np.linalg.norm(b[:2] - xy) < 0.2 and tilt < 20)

FACE = -np.pi / 2                                                # facing the second table
RIGHT, LEFT = np.array([0.40, -0.12]), np.array([0.40, 0.12])    # where each hand reaches best, robot frame
turned = lambda v: np.array([v[1], -v[0]])                       # robot frame -> world when facing FACE
NEAR = np.array([-0.09, 0.0])                                    # set cubes down from 5 cm closer than the pick reach
drop = {"bottle": (np.array([-0.01, -1.31]), 0.085), "box_red": (np.array([0.23, -1.21]), 0.03),
        "box_red2": (np.array([0.47, -1.21]), 0.03), "box_green": (np.array([0.22, -1.31]), 0.03)}
result = dict(seed=a.seed, delivered={}, error=None)
try:
    def bottle_spot():
        p = find("blue_bottle", np.array([0.40, -0.12])); return None if p is None else p[:2] - RIGHT
    go("walk to the counter", [0.0, 0.0], 0.0, False, bottle_spot)
    pick("right", "blue_bottle", np.array([0.40, -0.12]), "bottle", force=30.0)
    go("carry bottle to table 2", drop["bottle"][0] - turned(RIGHT + NEAR), FACE, True)
    place("right", "bottle", *drop["bottle"])

    go("back for the red cubes", [0.0, 0.21], 0.0, False)
    pick("right", "red_object", np.array([0.38, 0.08]), "box_red")
    pick("left", "red_object", np.array([0.38, 0.34]), "box_red2")
    stand = drop["box_red"][0] - turned(RIGHT) + [0.0, 0.0]
    stand[0] = 0.5 * ((drop["box_red"][0] - turned(RIGHT))[0] + (drop["box_red2"][0] - turned(LEFT))[0])
    stand[1] += NEAR[0]
    go("carry red cubes to table 2", stand, FACE, True)
    place("right", "box_red", *drop["box_red"]); place("left", "box_red2", *drop["box_red2"])

    go("back for the green cube", [0.0, -0.28], 0.0, False)
    pick("right", "green_object", np.array([0.38, -0.40]), "box_green")
    go("carry green cube to table 2", drop["box_green"][0] - turned(RIGHT + NEAR), FACE, True)
    place("right", "box_green", *drop["box_green"])
    status[0] = "done"; s.step(500)
except (Failed, SafetyStop) as e:
    result["error"] = f"{status[0]}: {e}"; log.add(s.time, "failed", result["error"])
result["delivered"] = {n: on_table(n, xy, half) for n, (xy, half) in drop.items()}
result["success"] = all(result["delivered"].values()); result["fell"] = bool(s.d.qpos[2] < 0.5); result["sim_time"] = round(float(s.time), 1)
result["steps"] = {k: steps.count(k) for k in dict.fromkeys(steps)}; result["log"] = list(log)
json.dump(result, open(f"results/task_seed{a.seed}.json", "w"), indent=1, default=str)
if vw: vw.release()
print(json.dumps({k: v for k, v in result.items() if k != "log"}, default=str)); [print(l) for l in log]
