"""Left/right comparison of a walking policy: a limp shows up as unequal swing height, step length, stance time or joint range."""
import sys, numpy as np, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.walker import Walker
pol, v = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
s = G1Sim(ENVIRONMENTS["kitchen_mission"], render_hw=(120, 160)); s.reset(); s.d.qpos[0], s.d.qpos[1] = -6.0, 3.0; mujoco.mj_forward(s.m, s.d)
w = Walker(s, pol); m, d = s.m, s.d; floor = m.geom("floor").id
feet = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
names = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
T = 20.0; n = int(T / w.dt); prev = np.ones(2, bool); td = [[], []]; lo = [[], []]; zmax = [0, 0]; swing_z = [[], []]; q = [[], []]; t_td = [[], []]; cur_max = [0, 0]
for k in range(n):
    w.step([v, 0, 0] if k * w.dt > 1 else [0, 0, 0]); t = k * w.dt
    c = np.zeros(2, bool)
    for i in range(d.ncon):
        g = (d.contact[i].geom1, d.contact[i].geom2)
        if floor in g:
            b = m.geom_bodyid[g[0] if g[1] == floor else g[1]]
            for j in range(2): c[j] |= b == feet[j]
    if t > 4:
        for j in range(2):
            cur_max[j] = max(cur_max[j], d.xpos[feet[j]][2])
            if c[j] and not prev[j]: td[j].append(d.xpos[feet[j]][0]); t_td[j].append(t); swing_z[j].append(cur_max[j]); cur_max[j] = 0
            if (not c[j]) and prev[j]: lo[j].append(t)
        q[0].append(d.qpos[7:13].copy()); q[1].append(d.qpos[13:19].copy())
    prev = c
def stats(j):
    st = [l - t0 for t0, l in zip(t_td[j], lo[j][1:])] if lo[j] else []
    dur = [b - a for a, b in zip(t_td[j], t_td[j][1:])]
    stance = []
    for a in t_td[j]:
        nxt = [l for l in lo[j] if l > a]
        if nxt: stance.append(nxt[0] - a)
    return dict(swing_clearance_cm=100 * (np.mean(swing_z[j]) - 0.035) if swing_z[j] else 0, stance_s=np.mean(stance) if stance else 0,
                stride_m=np.mean(np.diff(td[j])) if len(td[j]) > 1 else 0, touchdowns=len(td[j]))
L, R = stats(0), stats(1); print(f"cmd {v} m/s; positive hip_pitch/knee etc. shown as range (max-min) in degrees")
for k in L: print(f"  {k:20s} left {L[k]:7.2f}  right {R[k]:7.2f}  diff {100*abs(L[k]-R[k])/max(abs(L[k]),abs(R[k]),1e-9):4.0f}%")
ql, qr = np.degrees(np.array(q[0])), np.degrees(np.array(q[1]))
for i, nme in enumerate(names):
    rl, rr = np.ptp(ql[:, i]), np.ptp(qr[:, i]); print(f"  range {nme:12s} left {rl:6.1f}  right {rr:6.1f}  | mean left {ql[:,i].mean():6.1f} right {qr[:,i].mean():6.1f}")
