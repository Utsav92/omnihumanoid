"""Mobile manipulation mission in simulation: start 1.4 m from the counter, walk around a crate (A* on collision geometry),
stand at the counter, perceive + pick the bottle, carry it to the second table, place it. Optionally record video."""
import sys, json, time, argparse, numpy as np, cv2, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.walker import Walker
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop, HOME_HIGH, THUMB_TUCK
from omni.perception.detector import RGBDPerception
from omni.memory.spatial import SpatialMemory
from omni.tasks.mission import MissionLog, make_map, walk_to, settle_standing, servo_to_pick_pose
from omni.control.policy_stand import stand_with_policy, stand_fast
from omni.tasks.pick_place import build_pick_place
from omni.recovery.agent import RecoveryAgent
from omni.worldmodel.outcome import OutcomeWorldModel

ap = argparse.ArgumentParser(); ap.add_argument("--policy", required=True); ap.add_argument("--video", default=None); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--carry_time", type=float, default=30); ap.add_argument("--carry_v", type=float, default=0.55); ap.add_argument("--carry_w", type=float, default=0.5); ap.add_argument("--env", default="kitchen_mission_far"); ap.add_argument("--vmax", type=float, default=0.6); ap.add_argument("--wmax", type=float, default=0.4); ap.add_argument("--slide_out", type=float, default=0.10); ap.add_argument("--thumb_rel", type=float, nargs=3, default=[1.0, 1.0, 0.0]); ap.add_argument("--crate_margin", type=float, default=0.38); ap.add_argument("--counter_margin", type=float, default=0.18); ap.add_argument("--hold_radius", type=float, default=0.0); ap.add_argument("--tempo", type=float, default=1.5, help="arm speed; 2.0 nudged the bottle after a walked handover"); ap.add_argument("--stand", choices=["balancer", "policy", "fast"], default="balancer", help="how to stand while the arm works"); ap.add_argument("--hard_friction", type=int, default=1); ap.add_argument("--friction", type=float, default=0.0); ap.add_argument("--at_counter", type=int, default=0); ap.add_argument("--squeeze", type=int, default=1); ap.add_argument("--late_obstacle", type=int, default=0); a = ap.parse_args(); rng = np.random.default_rng(a.seed)
s = G1Sim(ENVIRONMENTS[a.env], render_hw=(240, 320)); s.reset()
s.d.qpos[0] = (-0.02 if a.at_counter else -1.4) + rng.uniform(-0.1, 0.1); s.d.qpos[1] = rng.uniform(-0.15, 0.15); mujoco.mj_forward(s.m, s.d)
if a.hard_friction: s.m.opt.cone = 1; s.m.opt.impratio = 10.0     # elliptic friction cone: soft pyramidal cone let a gripped bottle creep ~2 mm/s
if a.friction: s.m.geom_friction[s.m.geom('bottle_body').id, 0] = a.friction
walker = Walker(s, a.policy); perc = RGBDPerception(s); mem = SpatialMemory(); log = MissionLog(); sm = SafetyMonitor(s)
vw = None; rend = None; cam = mujoco.MjvCamera(); cam.distance = 3.4; cam.azimuth = 55; cam.elevation = -28; cam.lookat[:] = [-0.4, -0.5, 0.7]
if a.video:
    vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 360)); rend = mujoco.Renderer(s.m, 360, 480)
next_t = [0.0]; status = ["start"]
feet = [s.m.body("left_ankle_roll_link").id, s.m.body("right_ankle_roll_link").id]; steps = []; air = [False, False]
def frame():
    for j, b in enumerate(feet):                       # count footsteps: a foot comes down after being clearly lifted
        z = s.d.xpos[b][2]
        if z > 0.06: air[j] = True
        elif air[j] and z < 0.045: air[j] = False; steps.append((s.time, j, status[0]))
    if vw is None or s.time < next_t[0]: return
    next_t[0] += 0.04                                   # one frame per 40 ms of simulated time: real-time playback
    rend.update_scene(s.d, cam); tp = rend.render()[:, :, ::-1].copy(); hd = cv2.resize(s.render("head_rgb")[:, :, ::-1], (480, 360))
    cv2.putText(tp, f"t={s.time:5.1f}s {status[0]}", (8, 22), 0, 0.6, (255, 255, 255), 2); vw.write(np.hstack([tp, hd]))
s.on_step = frame
class Rec:
    def maybe_record(self): pass
# walker steps are 20 ms; arm ticks are 10 ms: record from both
def walk(goal, yaw, **kw):
    kw.setdefault("vmax", a.vmax); kw.setdefault("wmax", a.wmax)      # the policy was trained on gentle turns: 0.8 m/s with 0.8 rad/s flips fell it
    return walk_to(s, walker, np.array(goal), yaw, mem, log, obstacles_cb=kw.pop("cb", None), **kw)
# occupancy map from collision geometry (static bodies); inflation = robot radius margin
make_map(mem, s, ["crate"], inflate=a.crate_margin); make_map(mem, s, ["counter", "table"], inflate=a.counter_margin)
status[0] = "walk to counter"; log.add(s.time, "mission_start", f"start {np.round(s.d.qpos[:2], 2).tolist()}")
# hook recording into the walker
_orig = walker.step
crate_xy = s.body_pos('crate')[:2]
def step_rec(cmd, **k):
    near = float(np.linalg.norm(s.d.qpos[:2] - crate_xy)) < a.hold_radius and not any(walker.hold)
    if a.hold_radius > 0 and not carrying[0]: walker.hold[0] = walker.hold[1] = bool(np.linalg.norm(s.d.qpos[:2] - crate_xy) < a.hold_radius)      # pass the crate with the arms close to the body
    _orig(cmd, **k); frame()
carrying = [False]
walker.step = step_rec; walker.frame = frame
def stand_here():
    t0 = s.time
    if a.stand == 'policy': stand_with_policy(s, walker, stop_secs=0.6, settle_secs=0.2)
    elif a.stand == 'fast': stand_fast(s, walker)
    else: settle_standing(s, walker)
    log.add(s.time, 'stand_ready', f'{s.time - t0:.1f} s from start of stop to arm-ready')
late = {"done": False}
goal = np.array([0.0, 0.0])
def cb():
    if int(s.time / 0.02) % 25 == 0 and np.linalg.norm(s.d.qpos[:2] - goal) < 1.0:
        seen = [d for d in perc.detect()[0] if d.label == "blue_bottle"]
        if seen:
            g = seen[0].centroid_world[:2] - np.array([0.40, -0.12])
            if np.linalg.norm(g - goal) < 0.25: goal[:] = g
    if a.late_obstacle and not late["done"] and s.d.qpos[0] > -1.0:    # a new obstacle appears in the robot's path after it starts walking
        late["done"] = True; make_map(mem, s, [], 0)
        p = s.d.qpos[:2]; mem.mark_box(p + np.array([0.7, 0.0]), [0.15, 0.15], 0.3); log.add(s.time, "new_obstacle", "unmapped box detected ahead"); return True
    return False
for _ in range(int(1.0 / 0.02)): walker.step(np.zeros(3))      # warm-up: settle into the walking posture before the first step
ok = True if a.at_counter else walk_to(s, walker, goal, 0.0, mem, log, obstacles_cb=cb, max_time=40, vmax=a.vmax, wmax=a.wmax, pos_tol=0.05, yaw_tol=0.06)
result = dict(arrived_counter=bool(ok))
if ok:
    status[0] = "servo to pick pose"; servo_to_pick_pose(s, walker, perc, mem, log)
    status[0] = "stand + pick"; stand_here(); sm = SafetyMonitor(s)
    arm = RightArm(s, sm, recorder=Rec(), tempo=a.tempo, waist_weight=0.5); wm = OutcomeWorldModel.load("runs/outcome_wm.pt"); agent = RecoveryAgent(s, arm, perc, wm, rng)
    _pk = arm.pick
    def pk(*A, **K):
        r = _pk(*A, **K); R_ = s.d.xmat[s.m.body('pelvis').id].reshape(3, 3)
        log.add(s.time, 'pick_result', f"{r.ok} {r.reason} {({k: v for k, v in r.data.items() if k != 'contacts'})} base {np.round(s.d.qpos[:2], 3).tolist()} yaw {np.arctan2(R_[1, 0], R_[0, 0]):.3f} obj_arg {np.round(A[1], 3).tolist()} true {np.round(s.body_pos('bottle'), 3).tolist()}")
        return r
    arm.pick = pk
    runner, state = build_pick_place(s, arm, perc, goal="plate", use_recovery=True, agent=agent)
    runner.nodes = [n for n in runner.nodes if n.name != "place"]
    try: picked = runner.run()
    except SafetyStop as e: picked = False; log.add(s.time, "safety_stop", str(e))
    log.add(s.time, 'bottle_z_after_pick', f'{s.body_pos("bottle")[2]:.3f}')
    result["picked"] = bool(picked); result["pick_events"] = [(round(e.t, 2), e.kind, e.node, e.detail) for e in runner.events]
    if picked:
        carrying[0] = True; status[0] = "carry to table"
        arm.cart([HOME_HIGH + np.array([s.d.qpos[0], s.d.qpos[1], 0]) + [0.05, 0.0, -0.05]], speed=0.08)   # tuck the bottle close to the body
        if a.squeeze: arm.set_hand(THUMB_TUCK, 1.0, 1.0)      # firm carry grip; walking vibration made the 30 N grasp creep
        s.step(100); sm.reset(); log.add(s.time, 'bottle_z_after_tuck', f'{s.body_pos("bottle")[2]:.3f}')
        s.balancer = None; walker.hold[1] = True
        if a.stand != 'policy': walker.reset()
        for _ in range(int(1.0 / 0.02)): walker.step(np.zeros(3))      # warm-up with the load in hand before the first step
        _o = walker.step
        def chk(cmd, **k):
            _o(cmd, **k)
            if s.body_pos('bottle')[2] < 0.76 and not late.get('dbg'):
                late['dbg'] = 1; bid = s.m.body('bottle').id; nb = set()
                for c in s.d.contact[:s.d.ncon]:
                    b1, b2 = s.m.geom_bodyid[c.geom1], s.m.geom_bodyid[c.geom2]
                    if bid in (b1, b2): nb.add(s.m.body(b2 if b1 == bid else b1).name)
                log.add(s.time, 'drop_contacts', f'{sorted(nb)} bottle {np.round(s.body_pos("bottle"),2).tolist()} hand {np.round(s.site_pos("right_grasp"),2).tolist()}')
            if int(s.time*50) % 100 == 0: log.add(s.time, 'carry', f'bottle z {s.body_pos("bottle")[2]:.3f} pos {np.round(walker.pose()[0],2).tolist()} yaw {walker.pose()[1]:.2f} cmd {np.round(cmd,2).tolist()} contact {arm.hand_contacts("bottle")[0]:.0f}N')
        walker.step = chk
        tp_ = s.body_pos('table'); drop = np.array([tp_[0] - 0.22, tp_[1] + 0.30 - 0.10]); stand = drop - np.array([-0.12, -0.40])     # table ahead, bottle ahead-right
        ok2 = walk(stand, -np.pi / 2, max_time=a.carry_time, vmax=a.carry_v, wmax=a.carry_w, pos_tol=0.08, yaw_tol=0.12)
        result["arrived_table"] = bool(ok2)
        if ok2:
            status[0] = "stand + place"; stand_here(); sm = SafetyMonitor(s)
            arm = RightArm(s, sm, recorder=Rec(), tempo=a.tempo, waist_weight=0.5); arm.thumb_release = a.thumb_rel      # re-aim for the new heading
            tp = s.body_pos("table")
            try:
                r = arm.place("bottle", drop, tp[2] + 0.35, slide_out=a.slide_out); result["place_ok"] = bool(r.ok); log.add(s.time, "place_result", str(r.data if hasattr(r, "data") else r))
            except SafetyStop as e: log.add(s.time, "safety_stop", str(e)); result["place_ok"] = False
            log.add(s.time, 'place_stages', str(getattr(arm, 'dbg', None)))
            s.step(250)
            b = s.body_pos("bottle"); on_table = abs(b[2] - (tp[2] + 0.35 + 0.085)) < 0.04
            tilt = float(np.degrees(np.arccos(np.clip(s.d.xmat[s.m.body("bottle").id].reshape(3, 3)[2, 2], -1, 1)))); result["bottle_tilt_deg"] = round(tilt, 1)
            on_table = on_table and tilt < 20 and np.linalg.norm(b[:2] - drop) < 0.2
            result["bottle_on_table"] = bool(on_table); result["bottle_pos"] = b.round(3).tolist()
result["success"] = bool(result.get("bottle_on_table", False) and result.get("place_ok", False)); result["sim_time"] = float(s.time); result["log"] = list(log)
result["fell"] = bool(s.d.qpos[2] < 0.5)
result["steps_to_counter"] = sum(1 for t in steps if t[2] in ("walk to counter", "servo to pick pose"))
result["steps_to_table"] = sum(1 for t in steps if t[2] == "carry to table"); json.dump(result, open(f"results/mission_seed{a.seed}.json", "w"), indent=1, default=str)
if vw: vw.release()
print(json.dumps({k: v for k, v in result.items() if k not in ("log", "pick_events")}, default=str)); [print(l) for l in log]
