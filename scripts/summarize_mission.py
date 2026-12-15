import json, glob, sys, numpy as np, collections
d = sys.argv[1] if len(sys.argv) > 1 else "results"
R = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/mission_seed*.json"))]
def stage(r):
    if r["success"]: return "success"
    if not r["arrived_counter"]: return "fail: did not reach counter (nav timeout)"
    if not r.get("picked"): return "fail: pick"
    if not r.get("arrived_table"): return "fail: did not reach table (nav timeout)"
    if not r.get("place_ok"): return "fail: place"
    return "fail: bottle not upright on table"
c = collections.Counter(stage(r) for r in R); n = len(R); k = sum(r["success"] for r in R)
p = k / n; z = 1.96; dd = 1 + z*z/n; ce = (p + z*z/(2*n))/dd; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/dd
ok = [r["sim_time"] for r in R if r["success"]]
out = dict(n=n, success=k, wilson95=[round(ce-h, 3), round(ce+h, 3)], failures=dict(c), falls=int(sum(r["fell"] for r in R)),
           success_sim_time_median_s=float(np.median(ok)) if ok else None)
json.dump(out, open(f"{d}/mission_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
