import json,glob,sys,re,collections,numpy as np
tag=sys.argv[1]; R=[json.load(open(f)) for f in glob.glob(f'results/{tag}/c_*.json')]; ok=[r for r in R if r['success']]
def plate_up(r):
    try: return json.load(open(f"results/{tag}/s_{r['seed']}.json"))['plate'][2] > 0.76
    except Exception: return False
st=[sum(int(re.search(r'(\d+) steps',l[2]).group(1)) for l in r['log'] if l[1]=='walk') for r in ok]
T=[r['sim_time'] for r in ok] or [0]
print(tag, f"delivered {len(ok)}/{len(R)}; plate still standing in {sum(plate_up(r) for r in ok)} of those; steps {np.mean(st) if st else 0:.0f}; time {np.mean(T):.1f}s", dict(collections.Counter((r['error'] or '')[:34] for r in R if not r['success'])))
