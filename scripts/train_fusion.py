import json, sys, time, numpy as np, torch, torch.nn as nn
from omni.policies.fusion import Fusion, MODS, param_count, H, K
dev = "mps" if torch.backends.mps.is_available() else "cpu"; torch.manual_seed(0); np.random.seed(0)
D = np.load("data/mm_dataset.npz"); N = len(D["ep"]); ep = D["ep"]; val_eps = set(np.unique(ep)[-50:])
isv = np.array([e in val_eps for e in ep]); tr_idx, va_idx = np.where(~isv)[0], np.where(isv)[0]
cs = D["chunk"].reshape(-1, 4); cm, csd = cs.mean(0), cs.std(0) + 1e-4
norm = {k: (D[k].mean(0), D[k].std(0) + 1e-4) for k in ["vision", "proprio"]}
T = {k: torch.tensor(D[k]) for k in D.files if k not in ("ep", "first", "phase")}
for k in ("vision", "proprio"): T[k] = (T[k] - torch.tensor(norm[k][0])) / torch.tensor(norm[k][1])
chunk_n = (T["chunk"] - torch.tensor(cm)) / torch.tensor(csd); obj_n = T["obj_rel"] / 0.2
ep_t = torch.tensor(ep); phase = torch.tensor(D["phase"])

def batch(idx):
    i = torch.as_tensor(idx); j = torch.clamp(i - 1, min=0); j = torch.where(ep_t[j] == ep_t[i], j, i)     # history: previous step in same episode
    g = lambda k: torch.stack([T[k][j], T[k][i]], 1).to(dev)
    b = dict(vision=g("vision"), depth=g("depth").unsqueeze(2), tactile=g("tactile"), wrench=g("wrench"), proprio=g("proprio"),
             spatial=g("spatial"), prev_action=g("prev_action"), lang=torch.ones(len(i), 2, dtype=torch.long, device=dev),
             audio=torch.zeros(len(i), 2, 1, 68, device=dev))
    b["audio"] = b["audio"][:, :, 0:1].reshape(len(i), 2, 1, 68)
    return b, chunk_n[i].to(dev), obj_n[i].to(dev)

def make_mask(B, present):
    m = torch.zeros(B, len(MODS), dtype=torch.bool, device=dev)
    for p in present: m[:, MODS.index(p)] = True
    return m

class AudioFix(nn.Module):   # adapt batch layout: audio encoder expects [B,1,L]
    pass

VARIANTS = {
    "vision_only": ["vision"], "vision_language": ["vision", "language"], "vision_language_proprio": ["vision", "language", "proprio", "prev_action"],
    "vision_language_proprio_tactile": ["vision", "language", "proprio", "prev_action", "tactile", "wrench"],
    "full": ["vision", "depth", "language", "proprio", "prev_action", "tactile", "wrench", "spatial"],   # audio: no microphone data in these demos -> always masked
}
def run(name, present, epochs, dropout=False):
    m = Fusion().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
    steps = epochs * (len(tr_idx) // 128); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps); t0 = time.time()
    for e in range(epochs):
        m.train(); perm = np.random.permutation(tr_idx)
        for s in range(0, len(perm) - 127, 128):
            b, y, o = batch(perm[s:s + 128]); mk = make_mask(len(y), present)
            if dropout:   # modality dropout so the full model learns to cope with missing sensors
                drop = torch.rand(len(y), len(MODS), device=dev) < 0.25; mk = mk & ~drop; mk[:, MODS.index("proprio")] |= torch.rand(len(y), device=dev) < 0.7
            pred, ob = m({**b, "audio": b["audio"].reshape(len(y), 2, 1, 68)}, mk)
            loss = (pred - y).abs().mean() + 0.2 * (ob - o).abs().mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        print(name, "epoch", e, f"loss {float(loss):.4f}", f"{time.time()-t0:.0f}s", flush=True)
    return m

@torch.no_grad()
def evaluate(m, present):
    m.eval(); errs, gr, ap = [], [], []
    for s in range(0, len(va_idx), 256):
        idx = va_idx[s:s + 256]; b, y, o = batch(idx); mk = make_mask(len(y), present)
        pred, _ = m({**b, "audio": b["audio"].reshape(len(y), 2, 1, 68)}, mk)
        e = (pred - y).abs(); ph = phase[idx].to(dev)
        errs.append(e.mean((1, 2)).cpu()); gr.append(e[:, :, 3].mean(1).cpu()); ap.append(e[:, :, :3].mean((1, 2))[ph < 0.5].cpu())
    return dict(l1_norm=float(torch.cat(errs).mean()), grip_l1=float(torch.cat(gr).mean()), approach_l1=float(torch.cat(ap).mean()))

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = dict(params_trainable=None, variants={}, full_with_dropout_test_time_removal={}, n_train=int(len(tr_idx)), n_val=int(len(va_idx)))
    for name, present in VARIANTS.items():
        m = run(name, present, epochs); res["params_trainable"] = param_count(m); res["variants"][name] = evaluate(m, present); print(name, res["variants"][name], flush=True)
        json.dump(res, open("results/fusion_ablation.json", "w"), indent=1)
    m = run("full_modality_dropout", VARIANTS["full"], epochs, dropout=True); torch.save(m.state_dict(), "runs/fusion_full.pt")
    full = VARIANTS["full"]; res["full_with_dropout_test_time_removal"]["none_removed"] = evaluate(m, full)
    for rm in ["vision", "depth", "proprio", "tactile", "spatial", "prev_action"]:
        pres = [p for p in full if p != rm and not (rm == "tactile" and p == "wrench")]; res["full_with_dropout_test_time_removal"][f"remove_{rm}"] = evaluate(m, pres)
    json.dump(res, open("results/fusion_ablation.json", "w"), indent=1); print(json.dumps(res, indent=1))
