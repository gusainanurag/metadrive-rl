"""
record_kaggle_output.py
Drop this in your metadrive/ folder alongside:
  - ppo_single_agent_v2.zip
  - vecnormalize_stats.pkl
Then run: python record_kaggle_output.py
"""

import cv2
import numpy as np
import gymnasium as gym
from metadrive import MetaDriveEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

ENV_CONFIG = {
    "num_scenarios": 100,
    "start_seed": 500,
    "traffic_density": 0.0,
    "use_render": False,
    "manual_control": False,
    "accident_prob": 0.0,
    "map": "S",
    "num_agents": 1,
    "horizon": 500,
}

class MetaDriveWrapper(gym.Env):
    def __init__(self):
        super().__init__()
        self.env = MetaDriveEnv(config=ENV_CONFIG)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self._frame_buffer = []
        self._prev_rc = 0.0    # add this

    def reset(self, seed=None, options=None):
        self._prev_rc = 0.0    # add this
        obs, info = self.env.reset()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        reward = self._shape_reward(info)
        # Grab frame every step
        frame = self.env.render(
            mode="top_down",
            film_size=(800, 600),
            screen_size=(800, 600),
        )
        if frame is not None:
            self._frame_buffer.append(frame)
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


if __name__ == "__main__":
    raw_env = MetaDriveWrapper()
    vec_env = DummyVecEnv([lambda: Monitor(raw_env)])
    vec_env = VecNormalize.load("vecnormalize_stats_v3.pkl", vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = PPO.load("ppo_single_agent_v3", env=vec_env)

    all_frames = []
    obs = vec_env.reset()
    episode = 0
    N_EPISODES = 3

    print(f"Recording {N_EPISODES} episodes...")

    while episode < N_EPISODES:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)

        if done[0]:
            episode += 1
            raw = info[0]
            status = "ARRIVED" if raw.get("arrive_dest") else \
                     "CRASH" if raw.get("crash") else \
                     "OOR" if raw.get("out_of_road") else "TIMEOUT"
            frames_this_ep = raw_env._frame_buffer.copy()
            all_frames.extend(frames_this_ep)
            raw_env._frame_buffer.clear()
            print(f"Episode {episode} | {status} | {len(frames_this_ep)} frames")
            obs = vec_env.reset()

    vec_env.close()

    if not all_frames:
        print("No frames captured — top_down render may not be supported. Try mode='rgb_array'")
    else:
        out_path = "agent_demo.mp4"
        h, w = all_frames[0].shape[:2]
        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            30,
            (w, h)
        )
        for f in all_frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"\nSaved {len(all_frames)} frames to {out_path}")