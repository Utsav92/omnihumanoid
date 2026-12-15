import json,glob,sys,numpy as np
tag=sys.argv[1]; R=[json.load(open(f)) for f in glob.glob(f'results/{tag}/c_*.json')]
ok=[r for r in R if r['success']]
print(tag,f"delivered {len(ok)}/{len(R)}; sim time mean {np.mean([r['sim_time'] for r in R]):.0f}s (successful {np.mean([r['sim_time'] for r in ok]) if ok else 0:.0f}s); falls {sum(bool(r['fell']) for r in R)}")
