# MetaDrive RL — Single Agent & Multi-Agent Cooperative Driving

Reinforcement learning for autonomous driving using [MetaDrive](https://github.com/metadriverse/metadrive). This repository tracks an ongoing project building from single-agent PPO to multi-agent cooperative driving.

**Series articles on Medium:** [link]

---

## Project Goal

Demonstrate that cooperative multi-agent behavior outperforms egoistic behavior in autonomous driving — relevant to real-world AD planning problems. Single-agent performance is the prerequisite.

---

## Current Status

| Stage | Status | Result |
|---|---|---|
| Single agent — straight road | ✅ Complete | 96% of theoretical optimal |
| Single agent — curves | 🔄 In progress | — |
| Single agent — traffic | ⏳ Pending | — |
| Multi-agent cooperative | ⏳ Pending | — |

---

## Reward Function

The reward function is derived from a minimum-time control formulation. No velocity or steering terms — the agent discovers efficient driving from the progress signal alone.

```
r = -1                    every timestep (time pressure)
  + delta_rc * 10         forward progress this step
  + 100                   on arrival (primary objective)
  - 100                   on crash (hard failure)
  - 100                   on out-of-road (hard failure)
```

**Why delta route completion, not absolute:** delta_rc rewards the transition (progress made this step), not the state (how far along the route). An agent that stops gets exactly -1 per step with no offset — stillness has no free reward. See the Medium article for the full derivation.

**Why no velocity or steering terms:** encoding these would bias the agent toward straight-road behavior, breaking generalization to curves and traffic. The agent learns to steer and accelerate appropriately because those are the only ways to increase delta_rc.

---

## Results — Single Straight Road

```
ep_len_mean:       91.4 steps
ep_rew_mean:       18.2
Theoretical max:   19.0
Success rate:      ~100%
```

Agent reaches the destination in 91.4 steps on average. Optimal at full throttle is 91 steps.

---

## Setup

```bash
git clone https://github.com/gusainanurag/metadrive-rl
cd metadrive-rl
pip install -r requirements.txt
```

MetaDrive must be installed from source for Python 3.12 compatibility:

```bash
pip install git+https://github.com/metadriverse/metadrive.git
```

---

## Training

```bash
python train_single_agent.py
```

Optional arguments:
```
--steps   Total training timesteps (default: 200000)
--seed    Random seed (default: 0)
--out     Output directory (default: ./outputs)
```

Outputs saved to `./outputs/`:
- `ppo_single_agent.zip` — trained model
- `vecnormalize_stats.pkl` — observation normalization stats (required at eval time)
- `checkpoints/` — intermediate checkpoints every 50k steps
- `logs/` — TensorBoard logs

---

## Evaluation & Video

Download trained model files and place in the project root, then:

```bash
python record_kaggle_output.py
```

Saves `agent_demo.mp4` to the project root.

Pretrained model: https://drive.google.com/drive/folders/1Q3GbAj6z_7qhFEpFFl9xP8FAx1Fo6s7P?usp=sharing

---

## Environment

- **Simulator:** MetaDrive 0.4.3
- **Observation:** 259-dim vector (lidar + vehicle state + navigation)
- **Action:** continuous [steering, acceleration] ∈ [-1, 1]²
- **Algorithm:** PPO via Stable Baselines 3 2.8.0
- **Hardware:** trained on Kaggle (CPU, ~45 mins for 200k steps)

---

## Reading

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.)
- MetaDrive paper: [Li et al. 2022](https://arxiv.org/abs/2109.12674)