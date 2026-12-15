import glob, json, numpy as np, torch
from omni.worldmodel.outcome import OutcomeWorldModel
torch.set_num_threads(2)
X, Y = [], []
for f in sorted(glob.glob("data/grasp_*.npz")):
    d = np.load(f); X.append(d["X"]); Y.append(d["Y"])
X = np.concatenate(X); Y = np.concatenate(Y)
Xi = X[:, :4]                                    # robot-observable inputs only: object xy + candidate grasp offset
rng = np.random.default_rng(0); idx = rng.permutation(len(Xi)); nt = int(0.8 * len(Xi))
tr, te = idx[:nt], idx[nt:]
wm = OutcomeWorldModel(n_models=5); wm.fit(Xi[tr], Y[tr][:, [0, 1, 2, 3, 4]], epochs=150)
mu, sd = wm.predict(Xi[te]); y = Y[te]
def auc(p, t):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(len(p)); n1 = t.sum(); n0 = len(t) - n1
    return float((r[t == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
res = dict(n_train=int(nt), n_test=int(len(te)), base_rate_success=float(y[:, 0].mean()),
           auc_success=auc(mu[:, 0], y[:, 0]), brier_success=float(np.mean((mu[:, 0] - y[:, 0]) ** 2)),
           brier_baseline=float(np.mean((y[:, 0].mean() - y[:, 0]) ** 2)), auc_knock=auc(mu[:, 1], y[:, 1]),
           acc_success=float(np.mean((mu[:, 0] > 0.5) == (y[:, 0] > 0.5))))
err = np.abs(mu[:, 0] - y[:, 0]); res["uncertainty_vs_error_corr"] = float(np.corrcoef(sd[:, 0], err)[0, 1])
q = np.quantile(sd[:, 0], [0.5]); res["mean_err_low_unc"] = float(err[sd[:, 0] <= q[0]].mean()); res["mean_err_high_unc"] = float(err[sd[:, 0] > q[0]].mean())
print(json.dumps(res, indent=1)); json.dump(res, open("results/worldmodel_outcome.json", "w"), indent=1)
wm.save("runs/outcome_wm.pt")
