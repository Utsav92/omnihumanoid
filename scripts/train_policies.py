import glob, json, sys, time, pickle, numpy as np, torch
from omni.policies.models import make_dataset, train
torch.set_num_threads(3)
demos = []
for f in sorted(glob.glob("data/tdart_*.npy")): demos += list(np.load(f, allow_pickle=True))
print(len(demos), "demos"); O, A = make_dataset(demos); print(O.shape, A.shape)
out = {}
for kind in sys.argv[1:] or ["bc", "act", "diffusion"]:
    t = time.time(); m, nrm, hist = train(kind, O, A, epochs=40 if kind != "diffusion" else 80)
    n_par = sum(p.numel() for p in m.parameters())
    torch.save(dict(state=m.state_dict(), norm=nrm.__dict__), f"runs/policy_{kind}.pt")
    out[kind] = dict(params=n_par, final_val=hist[-1]["val"], train_seconds=time.time() - t, n_demos=len(demos), n_samples=len(O)); print(kind, out[kind])
json.dump(out, open("results/policy_training_tactile_" + "_".join(sys.argv[1:] or ["all"]) + ".json", "w"), indent=1)
