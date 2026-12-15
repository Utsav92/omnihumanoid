"""Evaluate a locomotion checkpoint: velocity-command tracking, survival, on the training env (no pushes)."""
import sys, json, numpy as np
from stable_baselines3 import PPO
from omni.rl.walk_env import G1WalkEnv
path = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
pol = PPO.load(path, device="cpu"); res = []
for cmd in ([0.0, 0, 0], [0.3, 0, 0], [0.5, 0, 0], [-0.15, 0, 0], [0, 0.2, 0], [0, 0, 0.5], [0.3, 0, 0.4]):
    surv, err = [], []
    for k in range(n):
        e = G1WalkEnv(seed=100 + k, push=False); o, _ = e.reset(); e.cmd = np.array(cmd, float); o = e._obs(); vs = []; steps = 0
        for i in range(500):
            a, _ = pol.predict(o, deterministic=True); o, r, term, trunc, info = e.step(a); steps += 1
            if i > 100: vs.append(np.r_[info["vel"], info["wz"]])
            if term: break
        surv.append(steps == 500)
        if vs: err.append(np.abs(np.mean(vs, 0) - cmd))
    res.append(dict(cmd=cmd, survival=float(np.mean(surv)), mean_abs_err=np.mean(err, 0).round(3).tolist() if err else None))
    print(res[-1], flush=True)
json.dump(res, open(sys.argv[3] if len(sys.argv) > 3 else "results/walk_eval.json", "w"), indent=1)
