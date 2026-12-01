"""Train or demonstrate the PPO agent for MiniGrid DoorKey-8x8.

Yağmur Akpoyraz, Deep-Learning in Robotics and Intelligent Transportation Systems.
Run without flags to record the supplied policy, with --evaluate to score it,
or with --train to learn a new policy. Generated files go under runs/.
"""

import os
import csv
import tempfile
import shutil
import argparse
from dataclasses import dataclass
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt

from gymnasium import spaces
from gymnasium.wrappers import RecordVideo
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper

# ============================================================
# 0. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def here(*parts):
    return os.path.join(BASE_DIR, *parts)

# ============================================================
# 1. CONFIG
# ============================================================

@dataclass
class Config:
    env_id: str = "MiniGrid-DoorKey-8x8-v0"
    seed: int = 42

    # PPO HYPERPARAMETERS
    total_updates: int = 1500
    rollout_steps: int = 2048     # Number of environment steps collected per rollout
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    update_epochs: int = 10       # Number of optimization epochs per PPO update
    minibatch_size: int = 256     # Minibatch size used during PPO optimization
    learning_rate: float = 2.5e-4
    ent_coef: float = 0.05        # Entropy coefficient used to encourage exploration
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    eval_every: int = 20
    eval_episodes: int = 10
    success_rate_threshold: float = 0.85
    minimum_updates_before_stop: int = 100

    # Recording
    target_videos: int = 5
    max_record_attempts: int = 50
    fps: int = 4

    # Outputs
    model_path: str = here("models", "final_ppo_doorkey_.pt")
    run_dir: str = here("runs")

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

CFG = Config()

# ============================================================
# 1.5. ACTION PRUNING
# ============================================================

class PrunedActionWrapper(gym.ActionWrapper):
    """
    MiniGrid original actions: 0:left, 1:right, 2:forward, 3:pickup, 4:drop, 5:toggle, 6:done
    We ONLY need: 0, 1, 2, 3, 5 (Drop and Done are useless here)
    """
    def __init__(self, env):
        super().__init__(env)
        self.action_map = [0, 1, 2, 3, 5]
        self.action_space = spaces.Discrete(len(self.action_map))

    def action(self, action):
        return self.action_map[int(action)]

# ============================================================
# 2. REWARD SHAPING WRAPPER
# ============================================================

class DoorKeyRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.had_key = False
        self.door_seen_open = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.had_key = False
        self.door_seen_open = False
        return obs, info

    def _door_is_open_or_unlocked(self):
        try:
            grid = self.env.unwrapped.grid.grid
            for obj in grid:
                if obj is not None and obj.type == "door":
                    return (obj.is_open or not obj.is_locked)
        except Exception:
            return False
        return False

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped = -0.005  # Small step penalty

        carrying = self.env.unwrapped.carrying
        if carrying is not None and carrying.type == "key" and not self.had_key:
            shaped += 3.0
            self.had_key = True

        if self._door_is_open_or_unlocked() and not self.door_seen_open:
            shaped += 5.0
            self.door_seen_open = True

        if terminated and reward > 0:
            shaped += 10.0
            info["is_success"] = True
        else:
            info["is_success"] = False

        return obs, reward + shaped, terminated, truncated, info

# ============================================================
# 3. ENVIRONMENT & PREPROCESSING
# ============================================================

def make_env(seed=None, render_mode=None, shaped=True):
    env = gym.make(CFG.env_id, render_mode=render_mode)
    env = PrunedActionWrapper(env)

    if shaped:
        env = DoorKeyRewardWrapper(env)

    env = FullyObsWrapper(env)
    env = ImgObsWrapper(env)

    if seed is not None:
        env.reset(seed=seed)
    return env

def preprocess_obs(obs):
    obs = np.asarray(obs, dtype=np.float32)
    obs = np.transpose(obs, (2, 0, 1))
    obs = obs / 10.0
    return torch.tensor(obs, dtype=torch.float32)

# ============================================================
# 4. ORTHOGONAL INITIALIZATION
# ============================================================

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class ActorCriticCNN(nn.Module):
    def __init__(self, observation_space: spaces.Box, action_space: spaces.Discrete):
        super().__init__()
        h, w, c = observation_space.shape
        n_actions = action_space.n

        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, kernel_size=3, stride=1, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=2, stride=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=2, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros(1, c, h, w)
            n_flatten = self.cnn(sample).shape[1]

        self.shared = nn.Sequential(
            layer_init(nn.Linear(n_flatten, 256)),
            nn.ReLU(),
        )

        self.actor = nn.Sequential(
            layer_init(nn.Linear(256, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, n_actions), std=0.01),  # Small output scale for actor logits
        )

        self.critic = nn.Sequential(
            layer_init(nn.Linear(256, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

    def forward(self, x):
        features = self.cnn(x)
        features = self.shared(features)
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return logits, value

    def get_action_and_value(self, obs, action=None, deterministic=False):
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)

        if action is None:
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value

# ============================================================
# 5. ROLLOUT BUFFER
# ============================================================

class RolloutBuffer:
    def __init__(self):
        self.clear()

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def clear(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def compute_returns_and_advantages(self, last_value):
        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values + [last_value], dtype=np.float32)

        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(len(rewards))):
            next_nonterminal = 1.0 - dones[t]
            next_value = values[t + 1]
            delta = rewards[t] + CFG.gamma * next_value * next_nonterminal - values[t]
            last_gae = delta + CFG.gamma * CFG.gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values[:-1]
        return returns, advantages

# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate_success_rate(model, episodes=None, deterministic=True):
    if episodes is None:
        episodes = CFG.eval_episodes

    env = make_env(seed=CFG.seed + 10_000, shaped=True)
    successes = 0
    rewards = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=CFG.seed + 10_000 + ep)
        done = False
        total_reward = 0.0
        success = False

        while not done:
            obs_tensor = preprocess_obs(obs).unsqueeze(0).to(CFG.device)
            with torch.no_grad():
                action, _, _, _ = model.get_action_and_value(obs_tensor, deterministic=deterministic)

            obs, reward, terminated, truncated, info = env.step(int(action.item()))
            total_reward += reward
            done = terminated or truncated

            if info.get("is_success", False):
                success = True

        successes += int(success)
        rewards.append(total_reward)

    env.close()
    return successes / episodes, float(np.mean(rewards))

# ============================================================
# 7. TRAINING LOOP
# ============================================================

def train():
    print(f"Training on {CFG.device} (Optimized with Orthogonal Init)")
    os.makedirs(CFG.run_dir, exist_ok=True)
    output_dir = tempfile.mkdtemp(prefix="training-", dir=CFG.run_dir)
    checkpoint = os.path.join(output_dir, "policy.pt")
    print(f"Training outputs: {output_dir}")

    env = make_env(seed=CFG.seed, shaped=True)
    torch.manual_seed(CFG.seed)
    np.random.seed(CFG.seed)

    model = ActorCriticCNN(env.observation_space, env.action_space).to(CFG.device)
    optimizer = optim.Adam(model.parameters(), lr=CFG.learning_rate, eps=1e-5)

    buffer = RolloutBuffer()
    obs, _ = env.reset(seed=CFG.seed)

    episode_rewards = []
    recent_rewards = deque(maxlen=50)
    current_ep_reward = 0.0
    best_success_rate = -1.0

    for update in range(1, CFG.total_updates + 1):
        buffer.clear()

        for _ in range(CFG.rollout_steps):
            obs_tensor = preprocess_obs(obs).unsqueeze(0).to(CFG.device)

            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs_tensor)

            next_obs, reward, terminated, truncated, info = env.step(int(action.item()))
            done = terminated or truncated

            buffer.add(
                obs=obs_tensor.squeeze(0).cpu(),
                action=int(action.item()),
                log_prob=float(log_prob.item()),
                reward=float(reward),
                done=float(done),
                value=float(value.item()),
            )

            current_ep_reward += float(reward)
            obs = next_obs

            if done:
                episode_rewards.append(current_ep_reward)
                recent_rewards.append(current_ep_reward)
                current_ep_reward = 0.0
                obs, _ = env.reset()

        with torch.no_grad():
            last_obs_tensor = preprocess_obs(obs).unsqueeze(0).to(CFG.device)
            _, last_value = model.forward(last_obs_tensor)
            last_value = float(last_value.item())

        returns, advantages = buffer.compute_returns_and_advantages(last_value)

        obs_batch = torch.stack(buffer.obs).to(CFG.device)
        action_batch = torch.tensor(buffer.actions, dtype=torch.long).to(CFG.device)
        old_log_probs = torch.tensor(buffer.log_probs, dtype=torch.float32).to(CFG.device)
        returns_batch = torch.tensor(returns, dtype=torch.float32).to(CFG.device)
        advantages_batch = torch.tensor(advantages, dtype=torch.float32).to(CFG.device)

        advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

        batch_size = CFG.rollout_steps
        indices = np.arange(batch_size)

        for _ in range(CFG.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, CFG.minibatch_size):
                mb_idx = indices[start:start + CFG.minibatch_size]

                _, new_log_prob, entropy, new_value = model.get_action_and_value(
                    obs_batch[mb_idx], action_batch[mb_idx]
                )

                log_ratio = new_log_prob - old_log_probs[mb_idx]
                ratio = torch.exp(log_ratio)

                unclipped = ratio * advantages_batch[mb_idx]
                clipped = torch.clamp(ratio, 1.0 - CFG.clip_coef, 1.0 + CFG.clip_coef) * advantages_batch[mb_idx]

                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = 0.5 * nn.functional.mse_loss(new_value, returns_batch[mb_idx])
                entropy_loss = entropy.mean()

                loss = policy_loss + CFG.vf_coef * value_loss - CFG.ent_coef * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CFG.max_grad_norm)
                optimizer.step()

        if update % 5 == 0:
            mean_recent = np.mean(recent_rewards) if recent_rewards else 0.0
            print(f"Update {update:04d}/{CFG.total_updates} | Episodes {len(episode_rewards):04d} | Mean Reward(50): {mean_recent:.3f}")

        if update % CFG.eval_every == 0:
            success_rate, eval_reward = evaluate_success_rate(model, deterministic=True)
            print(f"---> Evaluation: Success Rate: {success_rate*100:.0f}%, Mean Reward: {eval_reward:.3f}")

            if success_rate > best_success_rate:
                best_success_rate = success_rate
                torch.save(model.state_dict(), checkpoint)

            if update >= CFG.minimum_updates_before_stop and success_rate >= CFG.success_rate_threshold:
                print(f"Solved! Real Success Rate reached: {success_rate*100:.0f}%")
                torch.save(model.state_dict(), checkpoint)
                break

    env.close()
    save_training_logs(episode_rewards, output_dir)
    return model

# ============================================================
# 8. LOGS
# ============================================================

def save_training_logs(episode_rewards, output_dir):
    with open(os.path.join(output_dir, "training-rewards.csv"), mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "reward"])
        for i, reward in enumerate(episode_rewards, start=1):
            writer.writerow([i, reward])

    if len(episode_rewards) > 0:
        moving = []
        window = 20
        for i in range(len(episode_rewards)):
            start = max(0, i - window + 1)
            moving.append(np.mean(episode_rewards[start:i + 1]))

        plt.figure(figsize=(10, 5))
        plt.plot(episode_rewards, alpha=0.35, label="Episode reward")
        plt.plot(moving, color='red', linewidth=2, label="Moving average (20 episodes)")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("PPO Training Performance on MiniGrid DoorKey-8x8")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "training-rewards.png"), dpi=160)
        plt.close()

# ============================================================
# 9. LOAD & RECORD VIDEOS
# ============================================================

def load_model():
    env = make_env(seed=CFG.seed, shaped=True)
    model = ActorCriticCNN(env.observation_space, env.action_space).to(CFG.device)
    model.load_state_dict(torch.load(CFG.model_path, map_location=CFG.device, weights_only=True))
    model.eval()
    env.close()
    return model

def record_successful_videos(model, deterministic=True):
    print("\nRecording demo videos (Target: 5 Successful Episodes)...")
    os.makedirs(CFG.run_dir, exist_ok=True)
    video_dir = tempfile.mkdtemp(prefix="demo-", dir=CFG.run_dir)
    print(f"Video output: {video_dir}")

    successes = 0
    attempts = 0
    video_paths = []

    while successes < CFG.target_videos and attempts < CFG.max_record_attempts:
        attempts += 1
        ep_dir = os.path.join(video_dir, f"episode_{successes + 1}")

        raw_env = make_env(seed=CFG.seed + 30_000 + attempts, render_mode="rgb_array", shaped=True)
        env = RecordVideo(raw_env, video_folder=ep_dir, episode_trigger=lambda x: True, name_prefix="demo", fps=CFG.fps, disable_logger=True)

        obs, _ = env.reset(seed=CFG.seed + 30_000 + attempts)
        done = False
        success = False

        while not done:
            obs_tensor = preprocess_obs(obs).unsqueeze(0).to(CFG.device)
            with torch.no_grad():
                action, _, _, _ = model.get_action_and_value(obs_tensor, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(int(action.item()))
            done = terminated or truncated
            if info.get("is_success", False):
                success = True

        env.close()

        if success:
            successes += 1
            mp4_files = [os.path.join(root, f) for root, _, files in os.walk(ep_dir) for f in files if f.endswith(".mp4")]
            if mp4_files:
                video_paths.append(sorted(mp4_files)[0])
            print(f"[{successes}/{CFG.target_videos}] Video recorded successfully!")
        else:
            shutil.rmtree(ep_dir, ignore_errors=True)

    if successes < CFG.target_videos:
        print("Failed to record enough successful videos.")
        return False, video_paths

    return True, video_paths

# ============================================================
# 10. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", action="store_true", help="Train a new policy from scratch.")
    modes.add_argument("--evaluate", action="store_true", help="Evaluate the supplied checkpoint on the ten fixed evaluation seeds.")
    args = parser.parse_args()

    if args.evaluate:
        if not os.path.isfile(CFG.model_path):
            parser.exit(1, f"Missing checkpoint: {CFG.model_path}\n")
        rate, mean_reward = evaluate_success_rate(load_model())
        print(f"Success: {rate:.0%} over {CFG.eval_episodes} episodes. Mean shaped return: {mean_reward:.2f}")
    else:
        if args.train or not os.path.isfile(CFG.model_path):
            agent = train()
        else:
            print(f"Loading trained policy from {CFG.model_path}")
            agent = load_model()

        ok, videos = record_successful_videos(agent, deterministic=True)
        if not ok:
            parser.exit(1, f"Recorded {len(videos)} successful episodes out of {CFG.target_videos} requested.\n")
        if os.name == "nt" and videos:
            os.startfile(os.path.abspath(videos[-1]))
