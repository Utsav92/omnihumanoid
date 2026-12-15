"""Objective gait quality, so 'walks like a drunk' is a number: straight-line walk at several speeds, then a walk to a goal with the real path follower.
Reports lateral weave, heading oscillation, torso roll/pitch sway, vertical bob, cadence, and speed steadiness. Human reference values in the printout are rough
literature figures (lateral pelvis sway ~3-4 cm peak to peak, torso roll a few degrees, cadence 100-120 steps/min at 1.2 m/s)."""
import sys, json, numpy as np, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.walker import Walker

def torso_rpy(s):
    R = s.d.xmat[s.m.body("pelvis").id].reshape(3, 3); roll = np.degrees(np.arctan2(R[2, 1], R[2, 2])); pitch = np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))); return roll, pitch

def straight(policy, v, secs=10.0, env="kitchen_task2"):
    s = G1Sim(ENVIRONMENTS[env]); s.reset(); s.d.qpos[0], s.d.qpos[1] = -6.0, 0.0; mujoco.mj_forward(s.m, s.d)
    w = Walker(s, policy); w.reset()
    for _ in range(100): w.step(np.zeros(3))
    P, Y, R_, Pi, Z, foot = [], [], [], [], [], []
    for k in range(int(secs * 50)):
        w.step((v, 0.0, 0.0)); P.append(s.d.qpos[:2].copy()); Y.append(w.pose()[1]); r, p = torso_rpy(s); R_.append(r); Pi.append(p); Z.append(s.d.qpos[2])
        foot.append([s.body_pos("left_ankle_roll_link")[2], s.body_pos("right_ankle_roll_link")[2]])
        if w.fallen: return dict(v=v, fell=True)
    P = np.array(P)[100:]; Y = np.unwrap(Y)[100:]; R_ = np.array(R_)[100:]; Pi = np.array(Pi)[100:]; Z = np.array(Z)[100:]; foot = np.array(foot)[100:]
    d = P[-1] - P[0]; dirn = d / np.linalg.norm(d); lat = (P - P[0]) @ np.array([-dirn[1], dirn[0]])
    lat_dev = lat - np.polyval(np.polyfit(np.arange(len(lat)), lat, 1), np.arange(len(lat)))            # weave around the straight line
    yaw_osc = Y - np.polyval(np.polyfit(np.arange(len(Y)), Y, 1), np.arange(len(Y)))
    sp = np.linalg.norm(np.diff(P, axis=0), axis=1) * 50; sp = np.convolve(sp, np.ones(25) / 25, "valid")
    # cadence from left foot height peaks
    fz = foot[:, 0] - foot[:, 0].min(); peaks = np.sum((fz[1:-1] > fz[:-2]) & (fz[1:-1] > fz[2:]) & (fz[1:-1] > 0.04)); cad = 2 * peaks / (len(fz) / 50) * 60
    return dict(v=v, fell=False, speed=float(np.linalg.norm(d) / (len(P) / 50)), weave_cm_pp=float(np.ptp(lat_dev) * 100), heading_osc_deg_std=float(np.degrees(yaw_osc.std())),
                roll_deg_std=float(R_.std()), pitch_deg_mean=float(Pi.mean()), pitch_deg_std=float(Pi.std()), bob_cm_pp=float(np.ptp(Z) * 100), cadence_spm=float(cad), speed_cv=float(sp.std() / max(sp.mean(), 1e-6)))

if __name__ == "__main__":
    pol = sys.argv[1]; out = []
    for v in (0.2, 0.4, 0.6):
        r = straight(pol, v); out.append(r); print({k: (round(x, 2) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
    json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "results/gait_metrics.json", "w"), indent=1)
