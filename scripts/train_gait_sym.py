"""Fine-tune the gait policy as a mirror-symmetric policy (no limp by construction). Resumes from a checkpoint."""
import argparse, os, time, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback
from omni.rl.gait_env import G1GaitEnv
from omni.rl.sym_policy import SymPolicy
from omni.rl.gait_stand_env import G1GaitStandEnv
from scripts.train_gait import Log

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=12_000_000); ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--out", default="runs/gait_sym"); ap.add_argument("--resume", required=True); ap.add_argument("--seed", type=int, default=100); ap.add_argument("--env", default="gait", choices=["gait", "stand"])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(3)
    env = VecMonitor(SubprocVecEnv([lambda i=i: (G1GaitStandEnv if a.env == 'stand' else G1GaitEnv)(seed=a.seed + i) for i in range(a.envs)]))
    model = PPO.load(a.resume, env=env, device="cpu", custom_objects=dict(policy_class=SymPolicy, ent_coef=0.0, learning_rate=lambda left: 5e-5 + 2.0e-4 * left))
    with torch.no_grad(): model.policy.log_std.fill_(float(np.log(0.3)))
    model.learn(a.steps, callback=[CheckpointCallback(2_000_000 // a.envs, a.out, "sym"), Log(os.path.join(a.out, "progress.csv"))], reset_num_timesteps=True)
    model.save(os.path.join(a.out, "final"))
