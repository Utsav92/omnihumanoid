"""Fine-tune the placing model on real table-2 views (runs/real_drop/*.npz, from actual carry runs) mixed with the synthetic ones. Runs of seed 204 are held out and used as the test."""
import glob, json, sys, numpy as np, torch, torch.nn.functional as F
from omni.policies.vla import VLA, bow

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); torch.manual_seed(0)
def load(files):
    d = [np.load(f) for f in files]; return [np.concatenate([x[k] for x in d]) for k in ("images", "poses", "prompts", "labels")]
real = sorted(glob.glob("runs/real_drop/*.npz")); test_f = [f for f in real if f.endswith("_204.npz")]; train_f = [f for f in real if f not in test_f]
Si, Sp, St, SY = load(sorted(glob.glob("runs/vlad_train_*.npz"))); Ri, Rp, Rt, RY = load(train_f); Ti, Tp, Tt, TY = load(test_f)
REP = 6
Xi = np.concatenate([Si] + [Ri] * REP); Xp = np.concatenate([Sp] + [Rp] * REP); Xt = np.concatenate([St] + [Rt] * REP); Y = np.concatenate([SY] + [RY] * REP)
print("synthetic", len(Si), "real train", len(Ri), "x", REP, "real test", len(Ti), flush=True)
tr_i = torch.as_tensor(Xi).permute(0, 3, 1, 2).contiguous(); te_i = torch.as_tensor(Ti).permute(0, 3, 1, 2).contiguous()
tr_w, te_w = bow(list(Xt)), bow(list(Tt)); tr_p, te_p = torch.as_tensor(Xp), torch.as_tensor(Tp); tr_y, te_y = torch.as_tensor(Y), torch.as_tensor(TY)
m = VLA().to(dev); m.load_state_dict(torch.load("runs/vla_drop.pt", map_location=dev)); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4); E_ = 15; bs = 64
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=E_ * (len(Xi) // bs))
def ev():
    m.eval(); errs = []
    with torch.no_grad():
        for s in range(0, len(te_i), 64):
            c, xy = m(te_i[s:s + 64].to(dev), te_w[s:s + 64].to(dev), te_p[s:s + 64].to(dev)); errs.append((xy.cpu() - te_y[s:s + 64, 2:].reshape(-1, 2, 2)).norm(dim=-1))
    m.train(); e = torch.cat(errs); return float(e.median()) * 100, float(e.mean()) * 100, float((e < 0.04).all(1).float().mean())
print("before fine-tuning: median %.1f cm mean %.1f cm within 4 cm %.0f%% (real held-out)" % (ev()[0], ev()[1], 100 * ev()[2]), flush=True)
for ep in range(E_):
    perm = torch.randperm(len(Xi)); tot = 0.0
    for s in range(0, len(perm) - bs + 1, bs):
        idx = perm[s:s + bs]; im = tr_i[idx].to(dev).float(); im = (im * (1 + 0.15 * (torch.rand(bs, 1, 1, 1, device=dev) - 0.5)) + 3 * torch.randn_like(im)).clamp(0, 255)
        c, xy = m(im, tr_w[idx].to(dev), tr_p[idx].to(dev)); loss = 20 * F.smooth_l1_loss(xy.contiguous(), tr_y[idx][:, 2:].reshape(-1, 2, 2).to(dev).contiguous(), beta=0.02)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss)
    md, mn, w4 = ev(); print(f"ep {ep + 1:2d} loss {tot / (len(perm) // bs):.4f} real held-out: median {md:.1f} cm mean {mn:.1f} cm within 4 cm {100 * w4:.0f}%", flush=True)
torch.save(m.state_dict(), "runs/vla_drop_ft.pt"); json.dump(dict(median_cm=md, mean_cm=mn, within4=w4, n_real_test=len(Ti)), open("results/vla_drop_real_eval.json", "w"))
