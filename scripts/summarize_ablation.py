
import json, numpy as np, collections
R_all = json.load(open("results/ablation_raw.json")); R = [r for r in R_all if not r.get("invalid")]; print("invalid (simulator blow-ups) excluded:", len(R_all) - len(R), "of", len(R_all)); out = {}
def wil(k, n):
    if n == 0: return [None, None]
    p = k / n; z = 1.96; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d; return [round(c-h,3), round(min(c+h,1),3)]
by = collections.defaultdict(list)
for r in R: by[(r["config"], r["cond"])].append(r)
for (c, cond), rs in by.items():
    k = sum(r["success"] for r in rs); n = len(rs)
    out.setdefault(c, {})[cond] = dict(success=k/n, n=n, wilson95=wil(k, n), mean_sim_time=float(np.mean([r["sim_time"] for r in rs])),
        mean_failures=float(np.mean([r["failures"] for r in rs])), safety_violations=int(sum(r["collisions"] for r in rs)))
for c in out:
    ks = [(sum(r["success"] for r in R if r["config"]==c)), len([r for r in R if r["config"]==c])]; out[c]["overall"] = dict(success=ks[0]/ks[1], n=ks[1], wilson95=wil(*ks))
json.dump(out, open("results/ablation.json", "w"), indent=1)
print(f"{'config':22s}" + "".join(f"{c:>16s}" for c in ["clean","nudge","slippery_heavy","camera_degraded","overall"]))
for c, d in out.items(): print(f"{c:22s}" + "".join(f"{d[k]['success']*100:>11.0f}% /{d[k]['n']:<3d}" for k in ["clean","nudge","slippery_heavy","camera_degraded","overall"]))
