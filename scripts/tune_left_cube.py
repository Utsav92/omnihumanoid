"""Left-hand cube pick: sweep the world-frame offset of the grasp point (the right hand's offset, mirrored badly, is why the left hand needs a second try). Same sequence as carry_pair.pick()."""
import itertools, sys, numpy as np, mujoco
from multiprocessing import Pool
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop

def trial(args):
    (dx, dy, dz), seed, side = args; rng = np.random.default_rng(seed)
    s = G1Sim(ENVIRONMENTS["kitchen_task2"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10.0
    s.d.joint("bottle_free").qpos[:3] = [3, 3, 0.1]
    cy = rng.choice([-0.2, 0.0, 0.2]); cxy = np.array([0.40 + rng.uniform(-0.02, 0.02), cy + rng.uniform(-0.02, 0.02)])
    j = s.d.joint("box_red_free"); j.qpos[:2] = cxy; j.qpos[2] = 0.73
    s.d.qpos[0] = rng.uniform(-0.02, 0.02); s.d.qpos[1] = cxy[1] + (0.12 if side == "right" else -0.12) + rng.uniform(-0.02, 0.02); mujoco.mj_forward(s.m, s.d)
    s.balancer = StandingBalancer(s); s.balancer.capture(); s.step(300)
    sm = SafetyMonitor(s); sm.cfg.max_com_error = 0.15
    hand = RightArm(s, sm, side=side, tempo=1.0, waist_weight=0.5, use_waist=True)
    try:
        _hc = hand.hand_contacts; calls = []
        def _wrap(o): 
            r_ = _hc(o); calls.append((round(float(r_[0]), 1), sorted(r_[1]))); return r_
        hand.hand_contacts = _wrap
        h = s.site_pos(side + "_grasp"); hand.cart([[h[0], h[1], 1.0]], 0.12); hand.ready(); s.balancer.capture()
        p0 = s.body_pos("box_red").copy(); p = np.array([p0[0] + dx, p0[1] + dy, 0.73 + dz])
        r = hand.pick_cube("box_red", p, lift=0.12, offset=np.zeros(3)) if __import__("os").environ.get("NEW") else hand.pick("box_red", p, lift=0.12, target_force=float(__import__("os").environ.get("TF", 15)), offset=np.zeros(3), max_shift=0.035)
        yaw = lambda: float(np.arctan2(*s.d.xmat[s.m.body("box_red").id].reshape(3, 3)[[1, 0], 0]))
        cy_ = np.degrees(yaw()); rel = (s.site_pos(side + "_grasp") - s.body_pos("box_red")).round(3).tolist(); tot_, per_ = hand.hand_contacts("box_red")
        if __import__("os").environ.get("QUIET") is None: print("DBG", side, "ok" if r.ok else r.reason[:22], "seed", seed, "cube yaw %.0f deg" % cy_, "site-cube", rel, {k: (round(v, 1) if not isinstance(v, (list, tuple)) else v) for k, v in r.data.items() if k in ("dz", "force")}, "contacts", calls[-2:], flush=True)
        if not r.ok: return (dx, dy, dz), side, False, r.reason
        hand.set_hand(hand.thumb, 1.0, 1.0); hand.cart([hand.H @ (hand.home + [0.05, 0, -0.03]) + [s.d.qpos[0], s.d.qpos[1], 0]], 0.08); s.step(200)
        return (dx, dy, dz), side, bool(s.body_pos("box_red")[2] > 0.8), "held" if s.body_pos("box_red")[2] > 0.8 else "dropped"
    except SafetyStop as e: return (dx, dy, dz), side, False, "safety"

if __name__ == "__main__":
    side = sys.argv[1]; offs = [tuple(map(float, o.split(","))) for o in sys.argv[2:]]
    jobs = [(o, sd, side) for o in offs for sd in range(int(__import__("os").environ.get("N", 8)))]
    with Pool(5) as pool: res = pool.map(trial, jobs)
    for o in offs:
        rr = [r for r in res if r[0] == o]; print(side, o, f"{sum(r[2] for r in rr)}/{len(rr)}", sorted({r[3] for r in rr if not r[2]}))
