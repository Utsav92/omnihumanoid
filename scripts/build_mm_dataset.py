import glob, pickle, numpy as np, torch, timm, time
dev = "mps" if torch.backends.mps.is_available() else "cpu"
dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=112).to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
K = 8; out = {k: [] for k in ["vision", "depth", "tactile", "wrench", "proprio", "spatial", "prev_action", "chunk", "obj_rel", "ep", "phase", "first"]}
eps = []
for f in sorted(glob.glob("data/mmdemos_*.pkl")): eps += pickle.load(open(f, "rb"))
t0 = time.time()
for ei, e in enumerate(eps):
    tr = np.asarray(e["traj"], np.float32); T = len(tr); obs = e["obs"]
    img = torch.tensor(np.stack([o["rgb"] for o in obs])).permute(0, 3, 1, 2).float().to(dev) / 255.0
    with torch.no_grad():
        feats = dino.forward_features((img - mean) / std)               # [T, 1+P, 384]
        v = torch.cat([feats[:, 0], feats[:, 1:].mean(1)], 1).cpu().numpy()
    for i in range(T - 1):
        idx = np.minimum(np.arange(i + 1, i + 1 + K), T - 1)
        out["chunk"].append(np.concatenate([tr[idx, :3] - tr[i, :3], tr[idx, 3:4]], 1)); out["vision"].append(v[i])
        out["depth"].append(obs[i]["depth"].astype(np.float32)); out["tactile"].append(obs[i]["tactile"] / 50.0); out["wrench"].append(obs[i]["wrench"] / 50.0)
        out["proprio"].append(np.r_[obs[i]["q"], tr[i, :3] - e["obj"], tr[i, 3]]); out["spatial"].append(e["tokens"])
        out["prev_action"].append(np.r_[tr[i, :3] - tr[max(i - 1, 0), :3], tr[i, 3] - tr[max(i - 1, 0), 3]]); out["obj_rel"].append(e["obj"] - tr[i, :3])
        out["ep"].append(ei); out["first"].append(i == 0); out["phase"].append(i / max(T - 2, 1))
    if ei % 50 == 0: print(ei, len(out["ep"]), f"{time.time()-t0:.0f}s", flush=True)
np.savez("data/mm_dataset.npz", **{k: np.array(v, np.float32) if k not in ("ep", "first") else np.array(v) for k, v in out.items()})
print("saved", len(out["ep"]), "samples from", len(eps), "episodes")
