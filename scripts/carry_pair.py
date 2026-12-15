"""Carry any two of the five counter objects (blue bottle, two red cubes, green cube, white plate) to the second table.

The scripted expert: walk to the counter (learned walking policy), pick one object with each hand (inverse kinematics guided by the head
camera; the plate comes from the rack position because the colour detector has no class for white), walk to table 2 and put both down.
This is also the demonstrator for the skill-level VLA (scripts/make_vla_data.py). Usage:
    python scripts/carry_pair.py --policy runs/walker_sym10M.zip --pair bottle,red1 --seed 0
Objects: bottle, red1, red2, green, plate. The plate always goes in the left hand, so its partner sits on the plate's lower-y side."""
import os, sys, json, argparse, numpy as np, cv2, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.walker import Walker
from omni.control.balance import stand_posture
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop
from omni.perception.detector import RGBDPerception
from omni.memory.spatial import SpatialMemory
from omni.tasks.mission import MissionLog, make_map, walk_to, settle_standing

BODY = {"bottle": "bottle", "red1": "box_red", "red2": "box_red2", "green": "box_green", "plate": "plate"}
LABEL = {"bottle": "blue_bottle", "red1": "red_object", "red2": "red_object", "green": "green_object", "plate": None}
HALF = {"bottle": 0.085, "red1": 0.03, "red2": 0.03, "green": 0.03, "plate": 0.09}
SLOT_Y = np.array([-0.40, -0.20, 0.0, 0.20, 0.40]); SLOT_X = 0.40; PLATE_SLOT = 4; PLATE_X = 0.34      # the plate sits nearer the edge: the left arm's reach is short there
FACE = -np.pi / 2
RIGHT, LEFT = np.array([0.40, -0.12]), np.array([0.40, 0.12]); NEAR = np.array([-0.09, 0.0])
turned = lambda v: np.array([v[1], -v[0]])
DROP = {"right": np.array([0.06, -1.51]), "left": np.array([0.30, -1.51])}
THUMB_PINCH = np.array([0.0, 0.46, 0.75]); FING_PINCH = np.array([-0.8, -1.2, -0.8, -1.2]); PINCH_OFF = np.array([0.009, -0.031, 0.014])


def make_layout(pair, rng):
    """Slot for each object. The plate stays in its rack at the left-hand end of the counter (slot 4: straight in front of the left hand, not across the body); the pair is placed side by side so each hand has one."""
    free = [0, 1, 2, 3]; others = [n for n in BODY if n != "plate"]
    if "plate" in pair:
        partner = [n for n in pair if n != "plate"][0]; slots = {partner: 3}
        rest = [n for n in others if n != partner]; rng.shuffle(rest)
        slots.update({n: sl for n, sl in zip(rest, [0, 1, 2])})
    else:
        a, b = pair; adj = [(1, 2), (2, 3)][rng.integers(2)]; lo, hi = (adj if rng.random() < 0.5 else adj[::-1])
        if "bottle" in pair: adj = (2, 3); lo, hi = 2, 3     # the bottle is only validated in the right hand (lower y)
        slots = {n: (lo if n == "bottle" else hi) for n in pair} if "bottle" in pair else {a: lo, b: hi}
        rest = [n for n in others if n not in pair]; rng.shuffle(rest)
        slots.update({n: sl for n, sl in zip(rest, [x for x in free if x not in (lo, hi)])})
    slots["plate"] = PLATE_SLOT
    return slots


def make_layout_unambiguous(pair, rng):
    """A layout where 'the red cube' means one cube: when only one red is named, the other red is not as close to the partner."""
    for _ in range(50):
        slots = make_layout(pair, rng)
        reds = [n for n in pair if n.startswith("red")]
        if len(reds) != 1: return slots
        partner = [n for n in pair if n != reds[0]][0]; other = "red2" if reds[0] == "red1" else "red1"
        if abs(SLOT_Y[slots[other]] - SLOT_Y[slots[partner]]) >= abs(SLOT_Y[slots[reds[0]]] - SLOT_Y[slots[partner]]) + 0.15: return slots
    return slots


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--policy", required=True); ap.add_argument("--pair", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video"); ap.add_argument("--tempo", type=float, default=1.0); ap.add_argument("--out", default="results/carry"); ap.add_argument("--quiet", action="store_true"); ap.add_argument("--kd", type=float, default=0.5); ap.add_argument("--vla"); ap.add_argument("--vla_drop"); ap.add_argument("--pick_cube", action="store_true"); ap.add_argument("--left_first", action="store_true"); ap.add_argument("--z2", type=float, default=0.0); ap.add_argument("--settle", type=float, default=0.0); ap.add_argument("--lvl2", type=int, default=0); ap.add_argument("--cx", type=float, default=0.0); ap.add_argument("--pause_b", type=int, default=50); ap.add_argument("--tw_secs", type=float, default=1.3); ap.add_argument("--leg_turn", type=float, default=0.0); ap.add_argument("--tol_b", type=float, default=0.04); ap.add_argument("--vback", type=float, default=0.3); ap.add_argument("--twist", type=int, default=0); ap.add_argument("--skip_pre", type=int, default=0); ap.add_argument("--tol_c", type=float, default=0.025); ap.add_argument("--yaw_c", type=float, default=0.05); ap.add_argument("--tol_t", type=float, default=0.08); ap.add_argument("--yaw_t", type=float, default=0.12); ap.add_argument("--stand_dx", type=float, default=0.0); ap.add_argument("--perturb", type=float, default=0.0); ap.add_argument("--sp", type=float, default=1.0); ap.add_argument("--wt", type=float, default=1.0); ap.add_argument("--wfree", type=float, default=0.4); ap.add_argument("--wcarry", type=float, default=0.3); ap.add_argument("--cube_back", type=int, default=1); ap.add_argument("--pause", type=int, default=0); ap.add_argument("--acc", type=float, default=None); ap.add_argument("--bottle_locator", default=None); ap.add_argument("--vcarry", type=float, default=0.45); ap.add_argument("--vfree", type=float, default=0.6); ap.add_argument("--hover_up", type=float, default=0.0); ap.add_argument("--left_dy", type=float, default=0.0); ap.add_argument("--plate_locator"); ap.add_argument("--drop_deeper", type=float, default=0.0); ap.add_argument("--slots_json"); ap.add_argument("--state"); ap.add_argument("--save_state"); ap.add_argument("--drop_shift", default="0,0"); ap.add_argument("--table_seed", type=int); ap.add_argument("--jitter_table", action="store_true"); ap.add_argument("--dump_drop", help="save real head-camera images at table 2 (with the true drop points) as training data for the placing model"); ap.add_argument("--record", help="save the motion (joint positions at 25 fps) for re-rendering in the house scene"); ap.add_argument("--prompt"); ap.add_argument("--heldout", action="store_true")
    a = ap.parse_args(); pair = tuple(a.pair.split(",")); rng = np.random.default_rng(a.seed)
    base_env = ENVIRONMENTS["kitchen_task2"]
    if a.plate_locator:
        from omni.sim.envs import add_plate_locator
        loc_xy = [float(v) for v in a.plate_locator.split(",")]
        def base_env_loc(spec): base_env(spec); add_plate_locator(spec, loc_xy)
        env_fn = base_env_loc
    else: env_fn = base_env
    if a.bottle_locator:
        from omni.sim.envs import add_bottle_locator
        bl = [float(v) for v in a.bottle_locator.split(",")]; _prev = env_fn
        def env_fn(spec): _prev(spec); add_bottle_locator(spec, bl[:2], bl[2], bl[3])
    s = G1Sim(env_fn, render_hw=(240, 320)); s.reset()
    s.m.opt.cone = 1; s.m.opt.impratio = 10.0
    if a.vla_drop or a.jitter_table:      # table 2 is not at exactly the same place every run: the placing stage has to find it
        trng = np.random.default_rng((a.table_seed if a.table_seed is not None else a.seed) + 555); s.m.body_pos[s.m.body("table").id][:2] += trng.uniform(-0.06, 0.06, 2); mujoco.mj_forward(s.m, s.d)
    slots = make_layout(pair, rng) if len(pair) == 2 else {}; where = {}
    if a.slots_json: slots = json.loads(a.slots_json)
    for n, sl in slots.items():
        if n == "plate": where[n] = np.array([PLATE_X, SLOT_Y[sl]]); continue
        xy = np.array([SLOT_X + rng.uniform(-0.02, 0.02), SLOT_Y[sl] + rng.uniform(-0.02, 0.02)]); where[n] = xy
        j = s.d.joint(f"{BODY[n]}_free"); j.qpos[:2] = xy; j.qpos[2] = 0.785 if n == "bottle" else 0.73
    cont = False
    if a.state:      # a later trip of the same session: every object starts where the previous trip left it (what was carried over is on table 2, not on the counter)
        st_ = json.load(open(a.state)); rb_ = st_.pop("_robot", None)
        for n, v in st_.items(): j = s.d.joint(f"{BODY[n]}_free"); j.qpos[:7] = v; where[n] = np.array(v[:2])
        if rb_: s.d.qpos[:7] = rb_["base"]; s.d.qpos[s.act_qadr] = rb_["joints"]; s.d.qvel[:] = 0; s.target[:] = rb_["joints"]; s.d.ctrl[:] = rb_["joints"]; cont = True      # the robot also stays where the last trip ended: at table 2
    if not cont: s.d.qpos[0] = -1.4 + rng.uniform(-0.1, 0.1); s.d.qpos[1] = rng.uniform(-0.15, 0.15)
    if cont and a.perturb > 0:      # test variety: the robot ends the previous trip a little differently every time
        s.d.qpos[0] += rng.uniform(-a.perturb, a.perturb); s.d.qpos[1] += rng.uniform(-a.perturb, a.perturb); dy_ = rng.uniform(-0.09, 0.09)
        qz = np.zeros(4); mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0.0, 1.0]), dy_); q2 = np.zeros(4); mujoco.mju_mulQuat(q2, qz, s.d.qpos[3:7].copy()); s.d.qpos[3:7] = q2
    mujoco.mj_forward(s.m, s.d)
    walker = Walker(s, a.policy); perc = RGBDPerception(s); mem = SpatialMemory(); log = MissionLog()
    make_map(mem, s, ["crate"], inflate=0.35); make_map(mem, s, ["counter"], inflate=0.18); make_map(mem, s, ["table"], inflate=0.12)
    # which hand takes which: lower y = right hand; the plate is always left (its partner is at lower y by construction)
    ys = {n: where[n][1] for n in pair}; right_obj, left_obj = sorted(pair, key=lambda n: ys[n]) if len(pair) == 2 else (pair[0], None)
    if "plate" in pair: left_obj = "plate"; right_obj = [n for n in pair if n != "plate"][0]
    hands = {"right": right_obj, "left": left_obj}

    vw = rend = None; cam = mujoco.MjvCamera(); cam.distance = 3.3; cam.azimuth = 40; cam.elevation = -32; cam.lookat[:] = [-0.2, -0.55, 0.65]
    if a.video: vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 360)); rend = mujoco.Renderer(s.m, 360, 480)
    nxt = [0.0]; nxr = [0.0]; rec = []; recs = []; status = ["start"]; steps = []; air = [False, False]
    feet = [s.m.body("left_ankle_roll_link").id, s.m.body("right_ankle_roll_link").id]
    def frame():
        for j, b in enumerate(feet):
            z = s.d.xpos[b][2]
            if z > 0.06: air[j] = True
            elif air[j] and z < 0.045: air[j] = False; steps.append(status[0])
        if a.record and s.time >= nxr[0]: nxr[0] += 0.04; rec.append(s.d.qpos.copy()); recs.append(status[0])
        if vw is None or s.time < nxt[0]: return
        nxt[0] += 0.04; rend.update_scene(s.d, cam); tp = rend.render()[:, :, ::-1].copy(); hd = cv2.resize(s.render("head_rgb")[:, :, ::-1], (480, 360))
        cv2.putText(tp, f"t={s.time:5.1f}s {status[0]}", (8, 22), 0, 0.6, (255, 255, 255), 2); vw.write(np.hstack([tp, hd]))
    s.on_step = frame; _step = walker.step
    def step_rec(cmd, **k):
        _step(cmd, **k); frame()
        if os.environ.get('DBGN') and status[0].startswith('carry') and int(s.time*50)%50==0: print('DBGN %.1f cmd %s z %.3f yaw %.2f pos %s'%(s.time,np.round(cmd,2),s.d.qpos[2],walker.pose()[1],np.round(s.d.qpos[:2],2)))
    walker.step = step_rec; walker.frame = frame

    class Failed(RuntimeError): pass
    held = []; grip = {}

    def twist_to(ang, secs=None):
        secs = secs or a.tw_secs
        status[0] = "turn the torso" if ang else "turn the torso back"
        wi = s.idx["waist_yaw_joint"]; q0 = float(s.target[wi]); n = int(secs / (5 * s.m.opt.timestep))
        for i in range(n): u = (i + 1) / n; u = u * u * (3 - 2 * u); s.target[wi] = q0 + (ang - q0) * u; s.step(5)
        s.step(100); tw[0] = float(ang); s.twist_ref = float(ang)
        if s.balancer is not None: s.balancer.capture()

    def walk_back(goal, yaw):
        """From the table to the counter without turning the feet: sideways, then backwards, facing the way the robot already faces."""
        status[0] = "walk back to the counter"; t0 = s.time; n0 = len(steps); goal = np.array(goal, float)
        s.balancer = None; walker.reset()
        for _ in range(a.pause_b): walker.step(np.zeros(3))
        for g, tol in ((np.array([goal[0], min(goal[1] - 0.5, -1.0)]), 0.12), (goal, a.tol_b)):
            tl = s.time
            while s.time - tl < 25.0 and not walker.fallen:
                pos = s.d.qpos[:2]; yw = walker.pose()[1]; dv = g - pos; cs, sn = np.cos(yw), np.sin(yw)
                ex, ey = cs * dv[0] + sn * dv[1], -sn * dv[0] + cs * dv[1]; eyaw = (yaw - yw + np.pi) % (2 * np.pi) - np.pi
                if np.hypot(ex, ey) < tol and abs(eyaw) < 0.15: break
                v = np.array([np.clip(1.3 * ex, -a.vback, 0.3), np.clip(1.3 * ey, -0.25, 0.25)]); nv = np.linalg.norm(v)
                if nv < 0.12: v *= 0.12 / max(nv, 1e-6)
                walker.step((v[0], v[1], float(np.clip(1.8 * eyaw, -0.4, 0.4))))
            if walker.fallen: raise Failed("walk back to the counter: did not arrive (fell)")
        settle_standing(s, walker)
        log.add(s.time, "walk", f"walk back to the counter: {len(steps) - n0} steps, {s.time - t0:.1f} s, pose {np.round(s.d.qpos[:2], 2).tolist()} yaw {walker.pose()[1]:.2f}")

    def go(name, goal, yaw, carrying, watch=None):
        status[0] = name; goal = np.array(goal, float)
        if s.balancer is not None:
            s.balancer = None; walker.reset()
            for _ in range(50 + a.pause): walker.step(np.zeros(3))      # settle into the walking posture with the load in hand before the first step
        def cb():
            if watch and int(s.time / 0.02) % 25 == 0 and np.linalg.norm(s.d.qpos[:2] - goal) < 1.0:
                g = watch()
                if g is not None and np.linalg.norm(g - goal) < 0.25: goal[:] = g
            return False
        t0 = s.time; n0 = len(steps); kw = dict(obstacles_cb=cb, follower_kw=dict(kd=a.kd, acc=a.acc) if carrying else None, max_time=30 if (carrying or not cont or n0) else 60, vmax=a.vcarry if carrying else a.vfree, wmax=a.wcarry if carrying else a.wfree)
        if carrying and abs(walker.pose()[1]) < 0.4:        # turning in place drifts into the counter edge (the hip hit it): turn away while backing up slightly
            t_turn = s.time
            while walker.pose()[1] > -1.25 and s.time - t_turn < 14.0 and not walker.fallen: walker.step((-0.25, 0.0, -0.4))
            for _ in range(25): walker.step(np.zeros(3))
        if n0 and abs(yaw) < 0.1 and not a.skip_pre: walk_to(s, walker, goal - [0.3, 0.0], yaw, mem, log, pos_tol=0.12, yaw_tol=0.2, **kw)
        at_counter = name == "walk to the counter"      # the cubes are picked from 9-10 cm to the side: standing 3 cm off put the left cube at 14 cm, the edge of the arm's reach, and only 65% of left-hand picks worked first time
        if not walk_to(s, walker, goal, yaw, mem, log, pos_tol=a.tol_c if at_counter else 0.05 if not carrying else a.tol_t, yaw_tol=a.yaw_c if at_counter else 0.1 if not carrying else a.yaw_t, **kw): raise Failed(f"{name}: did not arrive")
        settle_standing(s, walker)
        for retry in range(2):      # standing too close or turned after the handover: walk to the spot again rather than reach from a bad stance
            e = np.linalg.norm(s.d.qpos[:2] - goal); ey = abs((yaw - walker.pose()[1] + np.pi) % (2 * np.pi) - np.pi)
            if e < (0.10 if not carrying else 0.25) and ey < (0.2 if not carrying else 0.35): break      # with a load a re-walk is riskier than reaching from a slightly off stance
            log.add(s.time, "restand", f"{name}: off by {e:.2f} m / {ey:.2f} rad, trying again")
            s.balancer = None; walker.reset()
            for _ in range(50): walker.step(np.zeros(3))
            if not walk_to(s, walker, goal, yaw, mem, log, pos_tol=0.05, yaw_tol=0.1, **kw): raise Failed(f"{name}: did not arrive (retry)")
            settle_standing(s, walker)
        log.add(s.time, "walk", f"{name}: {len(steps) - n0} steps, {s.time - t0:.1f} s, pose {np.round(s.d.qpos[:2], 2).tolist()} yaw {walker.pose()[1]:.2f}")

    def find(label, near):
        seen = [d for d in perc.detect()[0] if d.label == label and np.linalg.norm(d.centroid_world[:2] - near) < 0.15]
        return min(seen, key=lambda d: np.linalg.norm(d.centroid_world[:2] - near)).centroid_world if seen else None      # the nearest to where it should be (the largest could be a cube already held in the other hand)
    tw = [0.0]      # torso twist about the waist (rad) while picking sideways to the walking direction
    def arm(side, waist=True):
        sm = SafetyMonitor(s); sm.cfg.max_com_error = 0.15      # reaching out with the other arm already loaded moves the centre of mass 0.15 m on stances that stay upright; falls are still caught by the pelvis-height check
        ar = RightArm(s, sm, side=side, tempo=a.tempo, waist_weight=0.5, use_waist=waist); ar.sp = a.sp; ar.wt = a.wt
        if tw[0]: ar.set_twist(float(s.d.qpos[s.act_qadr][s.idx["waist_yaw_joint"]]))
        return ar

    def hand_to(hand, thumb, fing, secs=1.0):
        g0 = s.target[hand.hand].copy(); tgt = np.concatenate([thumb, fing]); n = int(secs / (5 * s.m.opt.timestep))
        for i in range(n): s.target[hand.hand] = g0 + (tgt - g0) * (i + 1) / n; hand._tick()

    def pick_plate(hand):
        """Slide the open left hand in along the plate's plane and pinch its side edge between the thumb and two fingers."""
        h = s.site_pos("left_grasp"); hand.cart([[h[0], h[1], 1.0]], 0.12 * hand.sp); hand.ready()
        yaw_ = float(walker.pose()[1]); Rz_ = np.array([[np.cos(-yaw_), -np.sin(-yaw_), 0], [np.sin(-yaw_), np.cos(-yaw_), 0], [0, 0, 1]])
        hand.R = Rz_ @ hand.R; hand.cart([s.site_pos("left_grasp")], 0.05)      # the plate is 1 cm thick and the fingers gap 1.2 cm: align the hand with the world, not with a robot heading that is a few degrees off
        if s.balancer is not None: s.balancer.capture()
        pl = s.body_pos("plate"); pinch = np.array([pl[0], pl[1] + 0.09 - 0.04, pl[2]]); site = pinch - PINCH_OFF
        hand_to(hand, np.zeros(3), np.zeros(4), 1.0)
        hand.cart([[site[0], site[1] + 0.12, site[2] + 0.12], [site[0], site[1] + 0.12, site[2]]], 0.1)
        s.step(60)
        if s.balancer is not None: s.balancer.capture()      # the arm is now out in its working pose: the balance reference is taken here, as for placing
        hand.cart([site], 0.04); s.step(60)                      # slide in along the plate's plane
        hand_to(hand, THUMB_PINCH, FING_PINCH, 1.5); s.step(60)
        if s.balancer is not None: s.balancer.capture()
        tot, per = hand.hand_contacts("plate")
        if tot < 5.0: raise Failed(f"plate: pinch missed ({tot:.1f} N) site err {np.round(s.site_pos('left_grasp') - site, 3).tolist()} plate moved {np.round(s.body_pos('plate') - pl, 3).tolist()} base {np.round(s.d.qpos[:2], 3).tolist()} yaw {walker.pose()[1]:.2f}")
        ax = s.d.xmat[s.m.body("plate").id].reshape(3, 3)[:, 2]; psi = float(np.arctan2(ax[1], ax[0]))      # (turning the hand to undo the pinch's yaw pushed the base over: the 2.4 cm slot takes the yawed plate as it is)
        log.add(s.time, "plate_yaw", f"{np.degrees(psi):.0f} deg before lift")
        if s.balancer is not None: s.balancer.capture()
        z0 = s.body_pos("plate")[2]; hand.cart([[site[0], site[1], site[2] + 0.07]], 0.05); s.step(120)
        dz = s.body_pos("plate")[2] - z0; f_ = hand.hand_contacts("plate")
        if dz < 0.03 or f_[0] < 5.0: raise Failed(f"plate: not lifted (dz {dz:.3f}, force {f_[0]:.1f} {list(f_[1])}, site err {np.round(s.site_pos('left_grasp') - site - [0, 0, 0.07], 3).tolist()}, plate {np.round(s.body_pos('plate') - pl, 3).tolist()})")
        hand_to(hand, THUMB_PINCH * np.array([1.0, 1.1, 1.1]), FING_PINCH * 1.15, 0.8); s.step(40)      # squeeze harder once it is clear of the rack: walking shakes the plate
        grip["plate"] = None

    def pick(side, name, waist=True):
        status[0] = f"pick {name} ({side} hand)"; hand = arm(side, waist); body = BODY[name]
        if name == "plate": pick_plate(hand)
        else:
            h = s.site_pos(side + "_grasp"); hand.cart([[h[0], h[1], 1.0]], 0.12 * hand.sp); hand.ready()
            if s.balancer is not None: s.balancer.capture()      # the balance reference is taken with the arm in its working pose (the other arm may already be loaded)
            for attempt in range(3):
                p = seen0.get(name) if (attempt == 0 and held and seen0.get(name) is not None) else find(LABEL[name], where[name] if attempt == 0 else s.body_pos(body)[:2])      # second pick: use the position seen before any arm moved
                if p is None and attempt == 0 and seen0.get(name) is not None: p = seen0[name]      # the raised arm hides it from the camera: use where it was seen a moment ago
                if p is None: raise Failed(f"{name}: not seen by the camera")
                offset = None
                if name != "bottle": p = np.array([p[0] + 0.009, p[1] - 0.006 + (a.left_dy if side == "left" else 0.0), 0.73 + (a.z2 if held else 0.0)]); offset = np.array([-0.004, 0.012, 0.0]) * hand.fl
                r = hand.pick_cube(body, p, lift=0.12, offset=offset) if (a.pick_cube and name != "bottle") else hand.pick(body, p, lift=0.12, target_force=30.0 if name == "bottle" else 15.0, offset=offset, max_shift=0.03 if offset is None else 0.035)
                log.add(s.time, "pick", f"{name} try {attempt + 1}: {r.ok} {r.reason} {({k: (round(float(v), 3) if not isinstance(v, (list, dict, tuple)) else v) for k, v in (r.data or {}).items() if k in ('dz', 'force', 'hand_to_obj')})}")
                if r.ok: break
                hand.set_hand(hand.thumb, 0.0, 1.0)
                h = s.site_pos(side + "_grasp"); back = hand.H @ np.array([-0.04, -0.08, 0.0]) * 1.0 if side == "right" else hand.H @ np.array([-0.04, 0.08, 0.0])
                hand.cart([h + back, [h[0] + back[0], h[1] + back[1], 1.0]], 0.08)
            if not r.ok: raise Failed(f"{name}: {r.reason}")
            hand.set_hand(hand.thumb, 1.0, 1.0)
            grip[name] = hand.H.T @ s.d.site(side + "_grasp").xmat.reshape(3, 3)
        pos = s.d.qpos[:2]; out = 0.10 if name == "plate" else 0.0
        if s.balancer is not None: s.balancer.capture()      # retracting the loaded arm shifts the centre of mass again: measure that move from where the lift ended
        hand.cart([hand.H @ (hand.home + [0.05, out, -0.03]) + [pos[0], pos[1], 0]], 0.08 * hand.sp)
        q = s.target[hand.ik.act].copy()
        if waist:
            q[7:] = 0.0
            if tw[0] and len(q) > 7: q[7] = tw[0]
            hand.joint_move(q, 1.0)
        walker.hold[0 if side == "left" else 1] = True; held.append(name)

    def place(side, name, xy):
        status[0] = f"place {name}"; hand = arm(side, waist=(side == "right"))
        if s.balancer is not None: s.balancer.capture()
        hand.ik.w[7:] = 0.25; top = float(s.body_pos("table")[2]) + 0.35; body = BODY[name]
        up = s.site_pos(side + "_grasp"); hand.cart([[up[0], up[1], max(up[2], 1.02)]], 0.1 * hand.sp)
        if name == "plate":
            xy = np.asarray(xy, float) + np.array([0.0, -0.07])      # taking the hand out drags the plate about 7-9 cm toward the table edge: set it down that much deeper
            c = s.body_pos("plate") - s.site_pos("left_grasp"); site_z = top + 0.09 + 0.012 - c[2]
            hand.cart([[xy[0] - c[0], xy[1] - c[1], max(s.site_pos("left_grasp")[2], site_z + 0.08)], [xy[0] - c[0], xy[1] - c[1], site_z]], 0.05); s.step(60)
            hand_to(hand, np.zeros(3), np.zeros(4), 1.5); s.step(100)
            p = s.site_pos("left_grasp"); out_ = hand.H @ (np.array([0.0, -0.12, 0.0]) * hand.fl); hand.cart([p + out_, p + out_ + [0.0, 0.0, 0.10]], 0.08)      # out along the plate's plane (the way the hand came in), not along its face: that dragged the plate over
        else:
            if name == "bottle":
                hand.R = hand.H @ grip[name]
                for _ in range(3):      # level the bottle up in the air (it leaves the grasp about 20 deg off vertical and then topples when set down); nothing to push against up here
                    axis = s.d.xmat[s.m.body(body).id].reshape(3, 3)[:, 2]; v = np.cross(axis, [0, 0, 1.0]); n = np.linalg.norm(v)
                    if n < 0.05: break
                    q = np.zeros(4); Rc = np.zeros(9); mujoco.mju_axisAngle2Quat(q, v / n, float(np.arcsin(min(n, 1.0)))); mujoco.mju_quat2Mat(Rc, q)
                    hand.R = Rc.reshape(3, 3) @ s.d.site(side + "_grasp").xmat.reshape(3, 3); p0 = s.site_pos(side + "_grasp")
                    for _ in range(3): hand.cart([p0], 0.05)
                    s.step(40)
                log.add(s.time, "level", f"bottle tilt {np.degrees(np.arccos(np.clip(s.d.xmat[s.m.body(body).id].reshape(3, 3)[2, 2], -1, 1))):.1f} deg in the air")
                at = np.array([xy[0], xy[1], top + HALF[name] + 0.05 + a.hover_up])
                hand.cart([[xy[0], xy[1], max(s.site_pos(side + "_grasp")[2], at[2])], at], 0.06)
                log.add(s.time, 'hover', f"bottle tilt {np.degrees(np.arccos(np.clip(s.d.xmat[s.m.body(body).id].reshape(3, 3)[2, 2], -1, 1))):.1f} deg at the hover point")
                for _ in range(a.lvl2):      # second levelling at the hover point just above the table (the tilt crept back from 3 to 12-16 deg on the way down); free air only a couple of moves, not dozens (the old loop wiggled the arm for 40 s in front of the table)
                    axis = s.d.xmat[s.m.body(body).id].reshape(3, 3)[:, 2]; v = np.cross(axis, [0, 0, 1.0]); n = np.linalg.norm(v)
                    if n < 0.05 or s.body_pos(body)[2] < top + HALF[name] + 0.03: break      # near the table the bottle's base is a pivot: rotating the hand then pushed the wrist to 120+ N, so only level in free air
                    q = np.zeros(4); Rc = np.zeros(9); mujoco.mju_axisAngle2Quat(q, v / n, float(np.arcsin(min(n, 1.0)))); mujoco.mju_quat2Mat(Rc, q)
                    hand.R = Rc.reshape(3, 3) @ s.d.site(side + "_grasp").xmat.reshape(3, 3)
                    for _ in range(3): hand.cart([at], 0.05)
                    s.step(40)
                hand.place(body, xy, top, half=HALF[name], press=0.006, settle=a.settle); log.add(s.time, 'bottle_place', str(hand.dbg)[:400])     # the bottle is levelled and already near the support: a deep press spiked the wrist force past the safety limit
            else:
                hand.R = hand.H @ grip[name]; h = float(s.body_pos(body)[2] - s.site_pos(side + "_grasp")[2])
                hand.place(body, xy, top, half=HALF[name] - h - 0.008, press=0.0, slide_out=0.04, retreat="back" if a.cube_back else "side")
        up = s.site_pos(side + "_grasp"); base = np.array([s.d.qpos[0], s.d.qpos[1], 0.0])
        hand.cart([[up[0], up[1], 1.04], hand.H @ (hand.home * [0.6, 0.85, 1.0]) + base + [0, 0, 0.04]], 0.1 * hand.sp)
        walker.hold[0 if side == "left" else 1] = False; held.remove(name)
        rest = s.m.key("stand").qpos[s.act_qadr][hand.ik.act].copy(); rest[1] += 0.18 if side == "left" else -0.18; hand.joint_move(rest, 2.0 / hand.sp)

    def on_table2(name):
        b = s.body_pos(BODY[name]); tb = s.body_pos("table"); R = s.d.xmat[s.m.body(BODY[name]).id].reshape(3, 3)
        inside = abs(b[0] - tb[0]) < 0.45 - 0.02 and abs(b[1] - tb[1]) < 0.30 - 0.02
        if name == "plate": return bool(inside and 0.70 < b[2] < 0.80)
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2] if name == "bottle" else np.max(np.abs(R[2])), -1, 1))))
        return bool(inside and abs(b[2] - (0.70 + HALF[name])) < 0.04 and tilt < 20)

    result = dict(seed=a.seed, pair=list(pair), true_pair=list(pair), hands=hands, layout={n: int(sl) for n, sl in slots.items()}, error=None)
    try:
        cls_of = lambda n: "red" if n.startswith("red") else n
        requested = sorted(cls_of(n) for n in pair)
        if a.vla and len(pair) == 2:       # the decisions come from the VLA, not from the expert: look at the counter, read the prompt, say which object goes in which hand and where it is
            import torch; sys.path.insert(0, "scripts")
            from make_vla_data import prompt_for
            from omni.policies.vla import VLA
            model = VLA(); model.load_state_dict(torch.load(a.vla, map_location="cpu")); model.eval()
            types = tuple(cls_of(n) for n in pair); prng = np.random.default_rng(a.seed + 999)
            if a.prompt: text = a.prompt
            elif a.heldout:     # wordings the model never saw in training (unknown words map to <unk>)
                nm = {"bottle": "blue bottle", "red": "red cube", "green": "green cube", "plate": "white plate"}
                text = str(prng.choice(["please grab the {a} and the {b} and put them on the other table", "could you bring the {a} together with the {b} to table two", "transfer the {a} and the {b} across to the other table"])).format(a=nm[types[0]], b=nm[types[1]])
            else: text = prompt_for(types, prng)
            status[0] = "look at the counter"
            walk_to(s, walker, np.array([-0.6, 0.1]), 0.0, mem, log, pos_tol=0.05 if cont else 0.08, yaw_tol=0.07 if cont else 0.2, max_time=60 if cont else 25, vmax=0.6, wmax=0.4)      # inside the pose range the model was trained on
            for _ in range(40): walker.step(np.zeros(3))
            img = s.render("head_rgb")[70:200]; pose = [float(s.d.qpos[0]), float(s.d.qpos[1]), float(walker.pose()[1])]
            (rc, lc), rxy, lxy = model.decide(img, text, pose)
            def resolve(c, xy, exclude=()):
                cand = [n for n in BODY if cls_of(n) == c and n not in exclude]
                return min(cand, key=lambda n: np.linalg.norm(s.body_pos(BODY[n])[:2] - xy)) if cand else None
            right_obj = resolve(rc, rxy); left_obj = resolve(lc, lxy, exclude=(right_obj,))
            log.add(s.time, "vla", f"prompt '{text}' -> right {rc} at {np.round(rxy, 2).tolist()}, left {lc} at {np.round(lxy, 2).tolist()}")
            result["prompt"] = text; result["vla"] = dict(right=rc, left=lc, right_xy=np.round(rxy, 3).tolist(), left_xy=np.round(lxy, 3).tolist())
            if right_obj is None or left_obj is None: raise Failed("vla: no such object")
            where[right_obj] = np.asarray(rxy, float); where[left_obj] = np.asarray(lxy, float)
            o1, o2 = right_obj, left_obj      # the model names the two objects; the hand for each follows a fixed rule: plate left, bottle right, otherwise the lower y on the right
            if "plate" in (o1, o2): left_obj = "plate"; right_obj = o2 if o1 == "plate" else o1
            elif "bottle" in (o1, o2): right_obj = "bottle"; left_obj = o2 if o1 == "bottle" else o1
            else: right_obj, left_obj = sorted((o1, o2), key=lambda n: where[n][1])
            where[right_obj] = np.asarray(rxy, float); where[left_obj] = np.asarray(lxy, float); pair = (right_obj, left_obj)
            ys = {n: where[n][1] for n in pair}; hands = {"right": right_obj, "left": left_obj}; result["hands"] = hands
        mid = np.array([SLOT_X, ys[pair[0]]]) if len(pair) == 1 else np.array([SLOT_X, 0.5 * (ys[pair[0]] + ys[pair[1]])]) if "plate" not in pair else np.array([SLOT_X, SLOT_Y[PLATE_SLOT] - 0.12])
        def spot():
            pts = [find(LABEL[n], where[n]) for n in pair if n != "plate"]
            if any(p is None for p in pts): return None
            ym = np.mean([p[1] for p in pts]) if "plate" not in pair else SLOT_Y[PLATE_SLOT] - 0.12
            return np.array([float(np.clip(np.mean([p[0] for p in pts]) - SLOT_X, -0.02, 0.02)), ym])      # every cube lies about 40 cm from the counter edge line: a camera estimate that says otherwise by more than 2 cm put the robot 5-7 cm too close
        twist_mode = bool(a.twist and cont and abs((FACE - walker.pose()[1] + np.pi) % (2 * np.pi) - np.pi) < 0.5)      # starts at table 2 facing it: no foot turns, twist the torso instead
        if twist_mode:
            walk_back([mid[0] - SLOT_X + a.cx, mid[1]], FACE + a.leg_turn); twist_to(float(np.clip(-walker.pose()[1], 0.3, 2.0)))
        else: go("walk to the counter", [mid[0] - SLOT_X, mid[1]], 0.0, False, spot)      # the plate pick is at the edge of the left arm's reach: stand 6 cm closer
        if len(pair) == 2 and "plate" not in pair and not twist_mode:      # stand centred on the two cubes as the camera sees them now (the VLA's positions can be 5-7 cm off, and a cube 5 cm from the hand or 14 cm to the side is what pushed cubes over)
            for _ in range(2):
                pts = [find(LABEL[n], where[n]) for n in pair]
                if any(q is None for q in pts): break
                ym = float(np.mean([q[1] for q in pts])); err = ym - float(s.d.qpos[1])
                if abs(err) <= 0.025: break
                log.add(s.time, "restand", f"stance {err:+.3f} m off the centre of the two cubes: side step")
                s.balancer = None; walker.reset()
                for _ in range(50): walker.step(np.zeros(3))
                walk_to(s, walker, np.array([float(s.d.qpos[0]), ym]), walker.pose()[1] if abs(walker.pose()[1]) > 0.3 else 0.0, mem, log, pos_tol=0.02, yaw_tol=0.08, max_time=15, vmax=0.3, wmax=0.3); settle_standing(s, walker)
        seen0 = {n: find(LABEL[n], where[n]) for n in pair if n != "plate"}      # looked at before an arm comes up in front of the camera
        if len(pair) == 2 and "plate" not in pair and LABEL[pair[0]] == LABEL[pair[1]]:      # two cubes of one colour: take both detections now and give the lower-y one to the right hand (the cube in the first hand would otherwise be mistaken for the second one)
            dets = sorted([d for d in perc.detect()[0] if d.label == LABEL[pair[0]]], key=lambda d: -d.pixels)[:2]
            if len(dets) == 2:
                lo, hi = sorted(dets, key=lambda d: d.centroid_world[1]); seen0[right_obj] = lo.centroid_world; seen0[left_obj] = hi.centroid_world
        if left_obj is None: pick("right", right_obj)      # a single object in the right hand
        elif False: pass       # the plate first: with the other arm already holding something the left arm could not lift it clear of the rack
        elif right_obj == "bottle" or (a.left_first and left_obj != "plate"): pick("left", left_obj, waist=True); pick("right", right_obj)      # the left reach twists the waist 27 deg, which swung a bottle already held in the right hand (tilt 10 -> 21 deg): take the cube first
        else: pick("right", right_obj); pick("left", left_obj, waist=True)
        dsh = np.array([float(v) for v in a.drop_shift.split(",")]); tj = s.body_pos("table")[:2] - np.array([0.25, -1.70])
        for k_ in DROP: DROP[k_] = DROP[k_] + tj + dsh      # drop spots follow the table and are moved along it so this trip leaves room for what is already there
        stand = DROP["right"] - turned(RIGHT + NEAR)
        for k_ in DROP: DROP[k_] = DROP[k_] - np.array([0.0, a.drop_deeper])      # set things down this much further onto the table than the stance suggests: the front 10 cm is too close to the edge
        stand = stand + np.array([a.stand_dx, 0.0])      # keeps the idle left arm clear of the drawer cabinet beside table 2
        if tw[0]: twist_to(0.0)
        go("carry to table 2", stand, FACE, True)
        if a.dump_drop:      # real views of table 2 from the walking robot with its hands full, and where the hands should set down (from the true table position)
            import os as _os; _os.makedirs(a.dump_drop, exist_ok=True); ims, pz, lb = [], [], []; t_ = s.body_pos("table")[:2]
            for _ in range(10):
                s.step(25); ims.append(s.render("head_rgb")[110:]); pz.append([s.d.qpos[0], s.d.qpos[1], walker.pose()[1]]); lb.append([0, 0, *(t_ + np.array([-0.19, 0.19])), *(t_ + np.array([0.05, 0.19]))])
            np.savez_compressed(f"{a.dump_drop}/drop_{a.pair.replace(',', '+')}_{a.seed}.npz", images=np.array(ims, np.uint8), poses=np.array(pz, np.float32), prompts=np.array(["leave both on the other table"] * len(ims)), labels=np.array(lb, np.float32))
        if a.vla_drop:      # placing decided by the VLA: look at table 2 and say where each hand sets its object down
            import torch
            from omni.policies.vla import VLA
            md = VLA(); md.load_state_dict(torch.load(a.vla_drop, map_location="cpu")); md.eval()
            img = s.render("head_rgb")[110:]; pose = [float(s.d.qpos[0]), float(s.d.qpos[1]), float(walker.pose()[1])]
            _, rxy, lxy = md.decide(img, "leave both on the other table", pose)
            DROP["right"] = np.asarray(rxy, float) + dsh - np.array([0.0, a.drop_deeper]); DROP["left"] = np.asarray(lxy, float) + dsh - np.array([0.0, a.drop_deeper])      # (the shift keeps clear of what an earlier trip put there)
            log.add(s.time, "vla_drop", f"right hand sets down at {np.round(rxy, 2).tolist()}, left at {np.round(lxy, 2).tolist()}; table is at {np.round(s.body_pos('table')[:2], 2).tolist()}")
            result["vla_drop"] = dict(right=np.round(rxy, 3).tolist(), left=np.round(lxy, 3).tolist(), table=np.round(s.body_pos("table")[:2], 3).tolist())
        place("right", right_obj, DROP["right"])
        if left_obj is not None: place("left", left_obj, DROP["left"])
        if a.save_state:      # before the next trip: both arms and hands back to the neutral standing pose, slowly, so the robot can walk with them
            status[0] = "arms back to standing pose"; d0 = mujoco.MjData(s.m); mujoco.mj_resetDataKeyframe(s.m, d0, 0); q0 = d0.qpos[s.act_qadr]; t0_ = s.target.copy()
            ai = [i for i, n in enumerate(s.act_names) if any(k in n for k in ("shoulder", "elbow", "wrist", "hand", "waist"))]
            for k in range(1, int(150 * a.wt) + 1): s.target[ai] = t0_[ai] + (q0[ai] - t0_[ai]) * k / int(150 * a.wt); s.step(5)
        status[0] = "done"; s.step(500)
    except (Failed, SafetyStop) as e:
        result["error"] = f"{status[0]}: {e}"; log.add(s.time, "failed", result["error"])
    result["delivered"] = {n: on_table2(n) for n in pair}; result["success"] = all(result["delivered"].values()) and result["error"] is None
    result["requested"] = requested
    if a.vla: result["picked_classes"] = sorted(cls_of(n) for n in pair); result["success"] = bool(result["success"] and result["picked_classes"] == requested)
    result["fell"] = bool(s.d.qpos[2] < 0.5); result["sim_time"] = round(float(s.time), 1); result["log"] = list(log)
    os.makedirs(os.path.dirname(a.out + "_x") or ".", exist_ok=True)
    json.dump(result, open(f"{a.out}_{a.pair.replace(',', '+')}_seed{a.seed}.json", "w"), indent=1, default=str)
    if a.save_state:
        st_ = {n: [float(x) for x in s.d.joint(f"{BODY[n]}_free").qpos[:7]] for n in BODY}; st_["_robot"] = dict(base=[float(x) for x in s.d.qpos[:7]], joints=[float(x) for x in s.d.qpos[s.act_qadr]]); json.dump(st_, open(a.save_state, "w"))
    if a.record: np.savez_compressed(a.record, qpos=np.array(rec, np.float32), status=np.array(recs), table=s.body_pos("table")[:2], locator=np.array([float(v) for v in a.plate_locator.split(",")]) if a.plate_locator else np.zeros(0), blocator=np.array([float(v) for v in a.bottle_locator.split(",")]) if a.bottle_locator else np.zeros(0), prompt=result.get("prompt", ""), pair=a.pair, success=bool(result["success"]), hands=json.dumps(result["hands"]))
    if vw: vw.release()
    if not a.quiet: print(json.dumps({k: v for k, v in result.items() if k != "log"}, default=str)); [print(l) for l in log]
    return result


if __name__ == "__main__":
    main()
