"""Train the skill-level VLA (omni/policies/vla.py) on runs/vla_train_*.npz, evaluate on the held-out runs/vla_test.npz (different layouts, seeds and prompts)."""
import sys, glob, json, time, argparse, numpy as np, torch, torch.nn.functional as F
from omni.policies.vla import VLA, bow, CLASSES

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--out", default="runs/vla.pt"); ap.add_argument("--prefix", default="vla"); ap.add_argument("--drop", action="store_true")
a = ap.parse_args(); torch.manual_seed(0); np.random.seed(0)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
def load(files):
    d = [np.load(f) for f in files]; return (np.concatenate([x["images"] for x in d]), np.concatenate([x["poses"] for x in d]), np.concatenate([x["prompts"] for x in d]), np.concatenate([x["labels"] for x in d]))
Xi, Xp, Xt, Y = load(sorted(glob.glob(f"runs/{a.prefix}_train_*.npz"))); Ti, Tp, Tt, TY = load([f"runs/{a.prefix}_test.npz"])
print("train", len(Xi), "test", len(Ti), "device", dev, flush=True)
tr_i = torch.as_tensor(Xi).permute(0, 3, 1, 2).contiguous(); te_i = torch.as_tensor(Ti).permute(0, 3, 1, 2).contiguous()
tr_w, te_w = bow(list(Xt)), bow(list(Tt)); tr_p, te_p = torch.as_tensor(Xp), torch.as_tensor(Tp); tr_y, te_y = torch.as_tensor(Y), torch.as_tensor(TY)
m = VLA().to(dev)
if a.drop: m.xy_mu.copy_(torch.tensor([0.06, -1.51, 0.30, -1.51])); m.xy_sd.copy_(torch.tensor([0.08, 0.08, 0.08, 0.08]))
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4); steps = a.epochs * (len(Xi) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
def set_loss(c, xy, y):
    # the model names the two objects and where they are; which hand takes which is a fixed rule applied afterwards, so the loss is the better of the two slot orders
    tc = y[:, :2].long(); txy = y[:, 2:].reshape(-1, 2, 2); out = []
    if a.drop: return 20 * F.smooth_l1_loss(xy, txy, beta=0.02, reduction="none").sum((-1, -2))
    for perm in ((0, 1), (1, 0)):
        ce = sum(F.cross_entropy(c[:, i], tc[:, perm[i]], reduction="none") for i in range(2))
        l1 = sum(F.smooth_l1_loss(xy[:, i], txy[:, perm[i]], beta=0.02, reduction="none").sum(-1) for i in range(2))
        out.append(ce + 20 * l1)
    return torch.minimum(out[0], out[1])

def batch(idx, train):
    im = tr_i[idx] if train else te_i[idx]; w = (tr_w if train else te_w)[idx]; p = (tr_p if train else te_p)[idx]; y = (tr_y if train else te_y)[idx]
    im = im.to(dev); 
    if train:       # brightness / contrast jitter and a little pixel noise
        im = im.float() * (1 + 0.15 * (torch.rand(len(idx), 1, 1, 1, device=dev) - 0.5)) + 8 * (torch.rand(len(idx), 1, 1, 1, device=dev) - 0.5) + 3 * torch.randn_like(im.float()); im = im.clamp(0, 255)
    return im, w.to(dev), p.to(dev), y.to(dev)
def evaluate():
    m.eval(); n = len(te_i); ok = 0; cls_ok = np.zeros(2); err = []; per = {}
    with torch.no_grad():
        for s in range(0, n, 128):
            idx = torch.arange(s, min(s + 128, n)); im, w, p, y = batch(idx, False); c, xy = m(im, w, p)
            pc = c.argmax(-1); tc = y[:, :2].long(); txy = y[:, 2:].reshape(-1, 2, 2); e0 = (xy - txy).norm(dim=-1); sw = txy[:, [1, 0]]; e1 = (xy - sw).norm(dim=-1)
            g0 = ((pc == tc).all(1) | a.drop) & (e0 < 0.04).all(1); g1 = ((pc == tc[:, [1, 0]]).all(1) & (e1 < 0.04).all(1)) & (not a.drop); good = g0 | g1
            e = torch.where(g1[:, None] & ~g0[:, None], e1, e0); ok += int(good.sum()); cls_ok += (pc == tc).float().sum(0).cpu().numpy(); err.append(e.cpu().numpy())
            for k in range(len(idx)):
                key = (CLASSES[int(tc[k, 0])], CLASSES[int(tc[k, 1])]); key = tuple(sorted(key)); d = per.setdefault(key, [0, 0]); d[0] += int(good[k]); d[1] += 1
    err = np.concatenate(err); m.train(); return ok / n, cls_ok / n, float(np.median(err)) * 100, float(err.mean()) * 100, per
t0 = time.time(); step = 0
for ep in range(a.epochs):
    perm = torch.randperm(len(Xi)); tot = 0.0
    for s in range(0, len(perm) - a.bs + 1, a.bs):
        im, w, p, y = batch(perm[s:s + a.bs], True); c, xy = m(im, w, p)
        loss = set_loss(c, xy, y).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss)
    acc, cacc, med, mean, per = evaluate()
    print(f"ep {ep + 1:2d} loss {tot / (len(perm) // a.bs):.3f}  decision-correct {acc * 100:5.1f}%  class acc R/L {cacc[0] * 100:.1f}/{cacc[1] * 100:.1f}  xy err median {med:.1f} cm mean {mean:.1f} cm  ({time.time() - t0:.0f}s)", flush=True)
torch.save(m.state_dict(), a.out)
json.dump(dict(decision_correct=acc, class_acc=cacc.tolist(), xy_err_median_cm=med, xy_err_mean_cm=mean, per_pair={"+".join(k): f"{v[0]}/{v[1]}" for k, v in per.items()}, n_train=len(Xi), n_test=len(Ti), epochs=a.epochs), open(f"results/{a.prefix}_offline.json", "w"), indent=1)
print(json.dumps({"+".join(k): f"{v[0]}/{v[1]}" for k, v in per.items()}))
