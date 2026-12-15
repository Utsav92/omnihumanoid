import argparse, os, time, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from omni.rl.gait_env import G1GaitEnv

class Log(BaseCallback):
    def __init__(self, path): super().__init__(); self.path = path; self.t0 = time.time()
    def _on_rollout_end(self):
        eps = self.model.ep_info_buffer
        if len(eps):
            with open(self.path, "a") as f:
                f.write(f"{self.num_timesteps},{np.mean([e['r'] for e in eps]):.1f},{np.mean([e['l'] for e in eps]):.0f},{time.time()-self.t0:.0f},{float(self.model.policy.log_std.exp().mean()):.3f}\n")
    def _on_step(self): return True

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=60_000_000)
    ap.add_argument("--envs", type=int, default=14); ap.add_argument("--out", default="runs/gait"); ap.add_argument("--resume", default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(4)
    env = VecMonitor(SubprocVecEnv([lambda i=i: G1GaitEnv(seed=i) for i in range(a.envs)]))
    lr = lambda left: 1e-4 + 5e-4 * left
    if a.resume:
        model = PPO.load(a.resume, env=env, device="cpu", custom_objects=dict(ent_coef=0.0, learning_rate=lambda left: 5e-5 + 2.5e-4 * left))
        with torch.no_grad(): model.policy.log_std.fill_(float(np.log(0.3)))       # entropy bonus had inflated the noise to 1.3
    else:
        model = PPO("MlpPolicy", env, n_steps=512, batch_size=1792, n_epochs=5, learning_rate=lr, gamma=0.99, gae_lambda=0.95,
                    ent_coef=0.006, clip_range=0.2, target_kl=0.02, device="cpu", seed=0,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128, 128], vf=[256, 256, 128]), log_std_init=-0.8))
    model.learn(a.steps, callback=[CheckpointCallback(4_000_000 // a.envs, a.out, "walk"), Log(os.path.join(a.out, "progress.csv"))],
                reset_num_timesteps=a.resume is None)
    model.save(os.path.join(a.out, "final"))
