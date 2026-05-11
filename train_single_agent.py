"""
train_single_agent.py
MetaDrive Single Agent PPO — v3
Reward: minimum time formulation with delta route completion shaping
"""

import os
import argparse
import gymnasium as gym
import numpy as np
from metadrive import MetaDriveEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

# ── Argument Parser ──
parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=200_000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="./outputs")
args = parser.parse_args()

os.makedirs(f"{args.out}/checkpoints", exist_ok=True)
os.makedirs(f"{args.out}/logs", exist_ok=True)

# ── Config ──
ENV_CONFIG = {
    "num_scenarios": 100,
    "start_seed": args.seed,
    "traffic_density": 0.0,
    "use_render": False,
    "accident_prob": 0.0,
    "map": "S",
    "num_agents": 1,
    "horizon": 500,
}

# ── Environment ──
class MetaDriveWrapper(gym.Env):
    def __init__(self, config=None):
        super().__init__()
        cfg = config if config is not None else ENV_CONFIG
        self.env = MetaDriveEnv(config=cfg)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self._prev_rc = 0.0

    def reset(self, seed=None, options=None):
        self._prev_rc = 0.0
        obs, info = self.env.reset()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        reward = self._shape_reward(info)
        return obs, reward, terminated, truncated, info

    def _shape_reward(self, info):
        r = -1.0
        delta_rc = info.get("route_completion", 0.0) - self._prev_rc
        r += delta_rc * 10.0
        self._prev_rc = info.get("route_completion", 0.0)
        if info.get("arrive_dest", False): r += 100.0
        if info.get("crash", False): r -= 100.0
        if info.get("out_of_road", False): r -= 100.0
        return r

    def close(self):
        self.env.close()

# ── Training ──
def make_env(seed_offset=0):
    def _init():
        cfg = {**ENV_CONFIG, "start_seed": seed_offset}
        return Monitor(MetaDriveWrapper(config=cfg))
    return _init

train_env = DummyVecEnv([make_env(args.seed)])
train_env = VecNormalize(
    train_env,
    norm_obs=True,
    norm_reward=False,
    clip_obs=10.0,
    gamma=0.99,
)

model = PPO(
    "MlpPolicy",
    train_env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=512,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.01,
    clip_range=0.2,
    vf_coef=0.5,
    max_grad_norm=0.5,
    verbose=1,
    device="cpu",
    tensorboard_log=f"{args.out}/logs/",
    policy_kwargs=dict(net_arch=[256, 256]),
)

checkpoint_cb = CheckpointCallback(
    save_freq=50_000,
    save_path=f"{args.out}/checkpoints/",
    name_prefix="ppo_metadrive",
)

print(f"Training for {args.steps:,} steps...")
model.learn(
    total_timesteps=args.steps,
    callback=checkpoint_cb,
    progress_bar=True,
)

model.save(f"{args.out}/ppo_single_agent")
train_env.save(f"{args.out}/vecnormalize_stats.pkl")
print(f"Done. Saved to {args.out}/")
train_env.close()