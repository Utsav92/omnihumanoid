import argparse, os, time, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from omni.rl.walk_env import G1WalkEnv

class Log(BaseCallback):
    def __init__(self, path): super().__init__(); self.path = path; self.t0 = time.time()
    def _on_rollout_end(self):
        eps = self.model.ep_info_buffer
        if len(eps):
            with open(self.path, "a") as f:
                f.write(f"{self.num_timesteps},{np.mean([e['r'] for e in eps]):.2f},{np.mean([e['l'] for e in eps]):.1f},{time.time()-self.t0:.0f}\n")
    def _on_step(self): return True

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--envs", type=int, default=14); ap.add_argument("--out", default="runs/walk"); ap.add_argument("--resume", default=None); ap.add_argument("--hands", type=int, default=0); ap.add_argument("--rand", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(2)
    env = VecMonitor(SubprocVecEnv([lambda i=i: G1WalkEnv(seed=i, hands=a.hands, randomize=a.rand) for i in range(a.envs)]))
    if a.resume: model = PPO.load(a.resume, env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, n_steps=256, batch_size=1792, n_epochs=5, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                    ent_coef=0.0, clip_range=0.2, device="cpu", seed=0,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]), log_std_init=-1.0))
    open(os.path.join(a.out, "progress.csv"), "a").write("") 
    model.learn(a.steps, callback=[CheckpointCallback(2_000_000 // a.envs, a.out, "walk"), Log(os.path.join(a.out, "progress.csv"))],
                reset_num_timesteps=a.resume is None)
    model.save(os.path.join(a.out, "final"))
