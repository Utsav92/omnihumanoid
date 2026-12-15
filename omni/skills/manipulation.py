"""Single-arm manipulation skills built on whole-arm+waist IK, ankle-strategy balance and contact feedback."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import mujoco
from ..control.ik import ArmIK

SEED = np.array([-0.5, -0.3, -0.1, 1.1, 0.1, -0.2, 0.2, 0.1, 0.0, 0.05])  # natural ready posture (arm 7 + waist 3)
HOME_HIGH = np.array([0.10, -0.24, 0.98])
THUMB_TUCK = np.array([0.0, 0.72, -1.74])                                 # measured: clears the palm approach path
GRASP_OFFSET = np.array([0.0, -0.01, 0.0])                                # bottle centre vs grasp site when closing


@dataclass
class SkillResult:
    ok: bool
    reason: str = ""
    data: dict | None = None


MIRROR = np.array([1, -1, -1, 1, -1, 1, -1, -1, -1, 1], float)        # right-arm posture -> left (arm 7 + waist yaw, roll, pitch)
FLIP = np.array([1.0, -1.0, 1.0])


class RightArm:
    """One arm; pass side="left" for the mirror image."""
    side = "right"

    def __init__(self, sim, safety=None, recorder=None, tempo=1.0, waist_weight=0.25, side="right", use_waist=True):
        self.s, self.safety, self.rec = sim, safety, recorder
        self.side = side; m = 1.0 if side == "right" else -1.0
        self.seed = (SEED if m > 0 else SEED * MIRROR)[: 10 if use_waist else 7]
        self.home = HOME_HIGH if m > 0 else HOME_HIGH * FLIP
        self.thumb = THUMB_TUCK if m > 0 else -THUMB_TUCK
        self.fl = np.ones(3) if m > 0 else FLIP
        self.tempo = tempo                   # 1 = the careful speeds the evaluations used
        self.sp = 1.0; self.wt = 1.0         # speed-up of the free-space moves and scale of the fixed settle waits (1 = unchanged); the final approach and the contact moves stay slow
        self.ik = ArmIK(sim, self.side, use_waist=use_waist, waist_weight=waist_weight)
        self.hand = sim.joints(self.side, "hand")
        lo, hi = sim.m.actuator_ctrlrange[self.hand].T
        self.closed = np.where(np.abs(hi) > np.abs(lo), hi, lo)
        self.closed[:3] = [0.0, 0.0, -1.74 * m]
        self.H = sim.heading(); self.R = self.H.copy()      # hand orientation follows the way the robot faces
        self.grip_level = 0.0; self.thumb_release = [1.0, 1.0, 0.0]
        self.q = sim.d.qpos[self.ik.qadr].copy()
        self.noise = 0.0; self.noise_rng = np.random.default_rng(0); self._walk = np.zeros(3); self.plan_trace = None
        self.obs_hook = None  # optional callable returning a multimodal observation dict, recorded with each trace sample
        self.obs_log = []
        self.trace = None   # optional list of (site_xyz, grip) samples for demonstration recording

    def set_twist(self, ang):
        """The torso is turned by ang about the waist while the legs keep their heading: the hand frame, the posture seed and the waist's working range follow the torso."""
        c, sn = np.cos(ang), np.sin(ang); self.twist = ang
        self.H = self.s.heading() @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]]); self.R = self.H.copy()
        if len(self.seed) > 7: self.seed = self.seed.copy(); self.seed[7] = ang
        for k, a in enumerate(self.ik.act):
            if "waist_yaw" in self.s.act_names[a]: self.ik.lo[k], self.ik.hi[k] = ang - 0.5, ang + 0.5

    # ---- low level
    def _tick(self, n=5):
        s = self.s
        if self.safety is not None:
            s.target[:] = self.safety.filter_command(s.target, n * s.m.opt.timestep)
        s.step(n)
        if self.rec is not None:
            self.rec.maybe_record()
        if self.safety is not None and not self.safety.monitor():
            raise SafetyStop(self.safety.reason)

    def joint_move(self, q, secs=2.5):
        secs /= self.tempo
        q0 = self.s.target[self.ik.act].copy()
        n = int(secs / (5 * self.s.m.opt.timestep))
        for i in range(n):
            a = (i + 1) / n; a = a * a * (3 - 2 * a)
            self.s.target[self.ik.act] = q0 + (q - q0) * a
            self._tick()
        self.q = q.copy()

    def cart(self, path, speed=0.1, ds=0.01):
        """Cartesian polyline tracking with IK warm start and per-step joint rate limiting. Returns max error (m)."""
        s = self.s; speed *= self.tempo
        cur = s.site_pos(f"{self.side}_grasp")
        pts = [cur] + [np.asarray(p, float) for p in path]
        worst = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            if self.safety is not None and not self.safety.check_target_point(b):
                raise SafetyStop("target outside safe workspace")
            n = max(int(np.linalg.norm(b - a) / ds), 1)
            for i in range(1, n + 1):
                p = a + (b - a) * i / n
                pe = p
                if self.noise > 0:     # DART-style disturbance: executed path is perturbed, planned path is what we label
                    self._walk = 0.9 * self._walk + self.noise_rng.normal(0, self.noise, 3); pe = p + np.clip(self._walk, -0.03, 0.03)
                    pe[2] = max(pe[2], 0.0)
                qn, err, ok = self.ik.solve(pe, self.R, iters=40, rot_weight=0.5, q_init=self.q, q_ref=self.seed, mu=0.001)
                self.q = self.q + np.clip(qn - self.q, -0.04, 0.04)
                s.target[self.ik.act] = self.q
                for _ in range(max(int(ds / speed / (5 * s.m.opt.timestep)), 1)):
                    self._tick()
                if self.trace is not None:
                    self.trace.append(np.r_[s.site_pos(f"{self.side}_grasp"), self.grip_level, self.hand_contacts("bottle")[0]])
                    if self.plan_trace is not None: self.plan_trace.append(np.r_[p, self.grip_level])
                    if self.obs_hook is not None: self.obs_log.append(self.obs_hook())
            worst = max(worst, float(np.linalg.norm(s.site_pos(f"{self.side}_grasp") - b)))
        return worst

    def set_hand(self, thumb, fingers_frac, secs=1.0):
        secs /= self.tempo
        tgt = np.concatenate([thumb, self.closed[3:] * fingers_frac])
        g0 = self.s.target[self.hand].copy()
        n = int(secs / (5 * self.s.m.opt.timestep))
        for i in range(n):
            self.s.target[self.hand] = g0 + (tgt - g0) * (i + 1) / n
            self._tick()
            self.grip_level = float(fingers_frac if i == n - 1 else self.grip_level + (fingers_frac - self.grip_level) / (n - i))
            if self.trace is not None and i % 4 == 0:
                self.trace.append(np.r_[self.s.site_pos(f"{self.side}_grasp"), self.grip_level, self.hand_contacts("bottle")[0]])
                if self.plan_trace is not None: self.plan_trace.append(np.r_[self.plan_trace[-1][:3] if self.plan_trace else self.s.site_pos(f"{self.side}_grasp"), self.grip_level])
                if self.obs_hook is not None: self.obs_log.append(self.obs_hook())
        self.grip_level = fingers_frac

    # ---- tactile model (simulated from MuJoCo contacts; NOT hardware measurements)
    def hand_contacts(self, obj):
        m, d = self.s.m, self.s.d
        f = np.zeros(6); per = {}; total = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            a = m.body(m.geom_bodyid[c.geom1]).name; b = m.body(m.geom_bodyid[c.geom2]).name
            if obj in (a, b):
                other = b if a == obj else a
                if other.startswith(f"{self.side}_hand"):
                    mujoco.mj_contactForce(m, d, i, f)
                    k = other.replace(f"{self.side}_hand_", "")
                    per[k] = per.get(k, 0.0) + float(f[0]); total += float(f[0])
        return total, per

    # ---- skills
    def ready(self):
        base = np.array([self.s.d.qpos[0], self.s.d.qpos[1], self.s.d.qpos[2] - self.s.m.key("stand").qpos[2]])   # follow the pelvis, including its height (walking crouch)   # targets are defined for a robot standing at the origin facing +x
        q, err, ok = self.ik.solve(self.H @ self.home + base, self.R, iters=1500, q_init=self.seed, q_ref=self.seed, mu=0.001)
        self.s.target[self.hand] = np.concatenate([self.thumb, [0] * 4])
        self.joint_move(q, 2.5 / self.sp); self.s.step(int(100 * self.wt))
        return SkillResult(ok=err < 0.10, data=dict(err=err))      # staging pose only; the camera-guided reach does the precise work

    def pick(self, obj, obj_pos, lift=0.10, min_force=2.0, target_force=30.0, max_force=250.0, offset=None, tactile=True, standoff=0.12, max_shift=0.02):
        """Side grasp of a vertical cylinder. obj_pos is the *perceived* position (may be noisy)."""
        s = self.s
        p = np.asarray(obj_pos, float) + (GRASP_OFFSET * self.fl if offset is None else np.asarray(offset, float))
        top = 0.92
        self.s.target[self.hand] = np.concatenate([self.thumb, [0] * 4])
        side = self.H @ np.array([0.0, -standoff, 0.0]) * self.fl; back = self.H @ np.array([-0.03, 0.0, 0.0]); q = p + side
        e1 = self.cart([[q[0] + back[0], q[1] + back[1], top], [q[0], q[1], top], [q[0], q[1], p[2] + 0.015]], 0.1 * self.sp)
        e2 = self.cart([[p[0], p[1], p[2] + 0.015]], 0.05); s.step(int(60 * self.wt))
        moved = float(np.linalg.norm(s.body_pos(obj)[:2] - np.asarray(obj_pos)[:2]))
        if moved > max_shift:
            return SkillResult(False, "object displaced during approach", dict(displacement=moved, approach_err=max(e1, e2)))
        # close with tactile feedback: increase finger closure until contact force is in band
        frac = 0.3
        if not tactile:       # ablation: no force feedback, close blindly to full
            self.set_hand(self.thumb, 1.0, 1.5); frac = 1.0
        else: self.set_hand(self.thumb, frac, 0.5)
        while frac < 1.0 and tactile:
            frac = min(frac + 0.1, 1.0); self.set_hand(self.thumb, frac, 0.25)
            tot, per = self.hand_contacts(obj)
            if tot >= target_force and len(per) >= 3:   # tactile feedback: stop closing at target grip force
                break
        s.step(60)
        tot, per = self.hand_contacts(obj)
        if tot < min_force:
            return SkillResult(False, "no contact: grasp missed", dict(force=tot, approach_err=max(e1, e2), hand_to_obj=(s.site_pos(f"{self.side}_grasp") - s.body_pos(obj)).round(3).tolist()))
        z0 = s.body_pos(obj)[2]
        self.cart([[p[0], p[1], p[2] + 0.015 + lift]], 0.08 * self.sp); s.step(int(120 * self.wt))
        dz = s.body_pos(obj)[2] - z0
        tot, per = self.hand_contacts(obj)
        if dz < 0.5 * lift or tot < min_force:      # lifted >= 5 cm and still in firm contact = held (lift tracking lags a little)
            return SkillResult(False, "grasp failed: object not lifted", dict(dz=dz, force=tot))
        if tot > max_force:
            return SkillResult(False, "excessive grip force", dict(force=tot))
        return SkillResult(True, "lifted", dict(dz=dz, force=tot, contacts=per, approach_err=max(e1, e2)))

    def pick_cube(self, obj, obj_pos, lift=0.12, offset=None, standoff=0.12, max_shift=0.035, want_force=35.0, tries=3):
        """Side grasp of a 6 cm cube with a check before the lift. Good grasps measured on this hand have the thumb and both middle-finger links on the cube (40-60 N, hand about 1.5 cm ahead and 1.7 cm to the side of the cube centre); anything weaker slipped or turned the cube on the way up.
        After closing it checks the contacts; if they are weak it opens, moves the hand by the difference to the good pose and closes again. The lift starts with 2 cm and a second check."""
        s = self.s; sgn = -1.0 if self.side == "right" else 1.0
        want = np.array([0.015, sgn * 0.017, 0.030])        # grasp site minus cube centre of a good grasp
        p = np.asarray(obj_pos, float) + (GRASP_OFFSET * self.fl if offset is None else np.asarray(offset, float))
        top = 0.92; self.s.target[self.hand] = np.concatenate([self.thumb, [0] * 4])
        side = self.H @ (np.array([0.0, -standoff, 0.0]) * self.fl); back = self.H @ np.array([-0.03, 0.0, 0.0]); q = p + side      # mirror first, then turn with the robot's heading (the other order moved the left hand's approach sideways)
        e1 = self.cart([[q[0] + back[0], q[1] + back[1], top], [q[0], q[1], top], [q[0], q[1], p[2] + 0.015]], 0.1)
        e2 = self.cart([[p[0], p[1], p[2] + 0.015]], 0.05); s.step(60)
        moved = float(np.linalg.norm(s.body_pos(obj)[:2] - np.asarray(obj_pos)[:2]))
        if moved > 0.08: return SkillResult(False, "object displaced during approach", dict(displacement=moved, approach_err=max(e1, e2)))
        if moved > max_shift:      # nudged by the fingers on the way in: the cube is still right there, so aim at where it is now and carry on with the grasp instead of giving up
            p[:2] += s.body_pos(obj)[:2] - np.asarray(obj_pos)[:2]; self.cart([[p[0], p[1], p[2] + 0.015]], 0.03); s.step(30)
        for k in range(tries):
            frac = 0.3; self.set_hand(self.thumb, frac, 0.5)
            while frac < 1.0:
                frac = min(frac + 0.1, 1.0); self.set_hand(self.thumb, frac, 0.25); tot, per = self.hand_contacts(obj)
                if tot >= want_force and len(per) >= 3: break
            s.step(60); tot, per = self.hand_contacts(obj); rel = s.site_pos(f"{self.side}_grasp") - s.body_pos(obj)
            if tot >= want_force and len(per) >= 3 and any("thumb" in n for n in per): break
            if k == tries - 1: break
            self.set_hand(self.thumb, 0.0, 0.6)      # weak grasp: open, move by the difference to the good pose, close again
            cur = s.site_pos(f"{self.side}_grasp"); corr = np.clip(want - rel, -0.025, 0.025); corr[2] = float(np.clip(want[2] - rel[2], -0.015, 0.015))
            self.cart([cur + corr], 0.04); s.step(30)
        if tot < 2.0: return SkillResult(False, "no contact: grasp missed", dict(force=tot, hand_to_obj=rel.round(3).tolist()))
        z0 = s.body_pos(obj)[2]; site0 = s.site_pos(f"{self.side}_grasp")
        self.cart([site0 + [0, 0, 0.02]], 0.04); s.step(40)       # lift 2 cm first and see whether the cube comes along
        tot, per = self.hand_contacts(obj)
        if s.body_pos(obj)[2] - z0 < 0.005 or tot < 5.0: return SkillResult(False, "grasp failed: object not lifted", dict(dz=s.body_pos(obj)[2] - z0, force=tot))
        self.cart([site0 + [0, 0, lift]], 0.08); s.step(120)
        dz = s.body_pos(obj)[2] - z0; tot, per = self.hand_contacts(obj)
        if dz < 0.5 * lift or tot < 2.0: return SkillResult(False, "grasp failed: object not lifted", dict(dz=dz, force=tot))
        return SkillResult(True, "lifted", dict(dz=dz, force=tot, contacts=per, approach_err=max(e1, e2)))

    def _tilt(self, obj):
        return float(np.degrees(np.arccos(np.clip(self.s.d.xmat[self.s.m.body(obj).id].reshape(3, 3)[2, 2], -1, 1))))

    def place(self, obj, target_xy, surface_z, release=True, press=0.012, half=0.085, slide_out=0.0, settle=0.0, retreat="side"):
        s = self.s; self.dbg = [("start", round(self._tilt(obj), 1), s.body_pos(obj)[2].round(3).item())]
        h_obj = s.body_pos(obj)[2] - s.site_pos(f"{self.side}_grasp")[2]
        site_z = surface_z + half + 0.012 - h_obj * 0   # object half-height + clearance (object centre at site height)
        cur = s.site_pos(f"{self.side}_grasp")
        if self.sp > 1.0:      # free-air leg fast to 7 cm above the final height, then only the last 7 cm slowly
            self.cart([[target_xy[0], target_xy[1], max(cur[2], site_z + 0.07)], [target_xy[0], target_xy[1], site_z + 0.07]], 0.07 * self.sp); self.cart([[target_xy[0], target_xy[1], site_z]], 0.06)
        else: self.cart([[target_xy[0], target_xy[1] - 0.0, cur[2] + 0.03], [target_xy[0], target_xy[1], site_z]], 0.07)
        s.step(int(80 * self.wt)); self.dbg.append(("above", round(self._tilt(obj), 1), s.body_pos(obj)[2].round(3).item()))
        if press:      # press the bottle base into the support so a tilted grasp self-aligns upright before release
            self.cart([[target_xy[0], target_xy[1], site_z - press]], 0.02); s.step(120)
        self.dbg.append(("pressed", round(self._tilt(obj), 1), s.body_pos(obj)[2].round(3).item()))
        if press and settle:      # base on the support: ease the grip so the bottle can come upright under its own weight before the hand lets go (it fell over when released leaning 12-16 deg)
            self.set_hand(self.thumb, settle, 1.0); s.step(120); self.dbg.append(("settled", round(self._tilt(obj), 1), s.body_pos(obj)[2].round(3).item()))
        self.set_hand(self.thumb * np.array(self.thumb_release), 1.0, 1.5 / self.sp); self.dbg.append(("thumb_off", round(self._tilt(obj), 1), str(self.hand_contacts(obj))))     # thumb lets go first, fingers still hold the bottle upright
        self.set_hand(self.thumb * np.array(self.thumb_release), 0.0, 2.0 / self.sp); s.step(int(100 * self.wt))     # then extend the thumb: tucked, it still pressed the bottle and dragged it over on the way up
        self.dbg.append(("released", round(self._tilt(obj), 1), s.body_pos(obj)[2].round(3).item(), {k: round(float(v), 1) for k, v in self.hand_contacts(obj)[1].items()} if isinstance(self.hand_contacts(obj)[1], dict) else self.hand_contacts(obj)))
        if slide_out:      # a small object: back the hand out sideways (the way it came in) before lifting
            out = self.H @ np.array([0.0, -slide_out, 0.005]) * 1.0 if self.side == "right" else self.H @ np.array([0.0, slide_out, 0.005])
            self.cart([s.site_pos(f"{self.side}_grasp") + out], 0.05 * self.sp)
        # retreat: up first (do not drag the released object), then sideways
        p = s.site_pos(f"{self.side}_grasp")
        out = self.H @ (np.array([0.0, -0.12, 0.0]) * self.fl) if retreat == "side" else self.H @ np.array([-0.15, 0.0, 0.0])      # "back": toward the robot, never sideways over the objects already on the table (the sideways retreat swept the wrist into the standing plate)
        up_ = 0.12 if self.sp <= 1.0 else 0.08
        self.cart([[p[0], p[1], p[2] + up_], [p[0] + out[0], p[1] + out[1], p[2] + up_]], 0.1 * self.sp)
        self.dbg.append(("retreated", round(self._tilt(obj), 1), s.body_pos(obj)[2].round(3).item()))
        return SkillResult(True, "released")


class SafetyStop(RuntimeError):
    pass
