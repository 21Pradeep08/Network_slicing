"""
DQN Agent (Stable-Baselines3 Wrapper)
=======================================
Deep Q-Network agent using Stable-Baselines3's DQN implementation.
Works directly with the continuous 15-dim observation space
(no discretization needed).
"""

import os
import numpy as np
from typing import Dict, Optional
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym


class TrainingMetricsCallback(BaseCallback):
    """
    Custom callback to track per-episode rewards, SLA violations,
    and other metrics during DQN training.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_sla_violations = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.current_sla_violations = 0

    def _on_step(self) -> bool:
        """Called at each training step."""
        # Accumulate reward
        reward = self.locals.get("rewards", [0])[0] if isinstance(
            self.locals.get("rewards"), np.ndarray
        ) else self.locals.get("rewards", 0)
        self.current_episode_reward += reward
        self.current_episode_length += 1

        # Check for SLA violations in info
        infos = self.locals.get("infos", [{}])
        if infos and isinstance(infos, list) and len(infos) > 0:
            info = infos[0]
            self.current_sla_violations += info.get("sla_violations", 0)

        # Check if episode ended
        dones = self.locals.get("dones", [False])
        if isinstance(dones, np.ndarray):
            done = dones[0]
        else:
            done = dones

        if done:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.episode_sla_violations.append(self.current_sla_violations)

            if self.verbose > 0 and len(self.episode_rewards) % 50 == 0:
                avg_reward = np.mean(self.episode_rewards[-50:])
                avg_sla = np.mean(self.episode_sla_violations[-50:])
                print(
                    f"[DQN] Episode {len(self.episode_rewards)} | "
                    f"Avg Reward: {avg_reward:.3f} | "
                    f"Avg SLA Violations: {avg_sla:.1f}"
                )

            # Reset counters
            self.current_episode_reward = 0.0
            self.current_episode_length = 0
            self.current_sla_violations = 0

        return True

    def get_training_history(self) -> Dict:
        """Return collected training metrics."""
        return {
            "rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "sla_violations": self.episode_sla_violations,
        }


class DQNAgent:
    """
    DQN Agent wrapper around Stable-Baselines3.

    Handles model creation, training with custom callbacks,
    evaluation, saving, and loading.
    """

    def __init__(self, env: gym.Env, config: Dict):
        """
        Args:
            env: Gymnasium environment instance.
            config: Full config dict from config.yaml.
        """
        self.env = env
        self.config = config
        dqn_cfg = config.get("dqn", {})

        # Build net architecture
        net_arch = dqn_cfg.get("net_arch", [256, 128, 64])

        # Create DQN model
        self.model = DQN(
            policy=dqn_cfg.get("policy", "MlpPolicy"),
            env=env,
            learning_rate=dqn_cfg.get("learning_rate", 0.0003),
            buffer_size=dqn_cfg.get("buffer_size", 50000),
            batch_size=dqn_cfg.get("batch_size", 64),
            gamma=dqn_cfg.get("gamma", 0.99),
            exploration_fraction=dqn_cfg.get("exploration_fraction", 0.3),
            exploration_final_eps=dqn_cfg.get("exploration_final_eps", 0.02),
            target_update_interval=dqn_cfg.get("target_update_interval", 1000),
            tensorboard_log=dqn_cfg.get("tensorboard_log", "outputs/logs/dqn_tensorboard"),
            policy_kwargs={"net_arch": net_arch},
            verbose=1,
            seed=config.get("data", {}).get("random_seed", 42),
        )

        # Metrics callback
        self.metrics_callback = TrainingMetricsCallback(verbose=1)
        self.training_history: Optional[Dict] = None

    def train(self, total_timesteps: Optional[int] = None):
        """
        Train the DQN agent.

        Args:
            total_timesteps: Override for total training steps.
        """
        timesteps = total_timesteps or self.config.get("dqn", {}).get(
            "total_timesteps", 100000
        )

        print(f"\n[DQN] Starting training for {timesteps} timesteps...")
        print(f"[DQN] Architecture: {self.config.get('dqn', {}).get('net_arch', [256, 128, 64])}")

        self.model.learn(
            total_timesteps=timesteps,
            callback=self.metrics_callback,
            progress_bar=True,
        )

        self.training_history = self.metrics_callback.get_training_history()
        print(f"[DQN] Training complete. Episodes: {len(self.training_history['rewards'])}")

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        """
        Get action from trained policy.

        Args:
            observation: 15-dim state vector.
            deterministic: Use greedy policy if True.

        Returns:
            Action index.
        """
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return int(action)

    def evaluate(self, env: gym.Env, n_episodes: int = 20) -> Dict:
        """
        Evaluate the trained agent over multiple episodes.

        Args:
            env: Evaluation environment.
            n_episodes: Number of evaluation episodes.

        Returns:
            Dict of evaluation metrics.
        """
        print(f"\n[DQN] Evaluating over {n_episodes} episodes...")

        episode_rewards = []
        episode_sla = []
        episode_qos = {"eMBB": [], "URLLC": [], "mMTC": []}
        all_actions = []

        for ep in range(n_episodes):
            obs, info = env.reset()
            total_reward = 0.0
            done = False

            while not done:
                action = self.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                all_actions.append(action)
                done = terminated or truncated

            metrics = env.get_episode_metrics()
            episode_rewards.append(total_reward)
            episode_sla.append(metrics["sla_violations"])
            for s in ["eMBB", "URLLC", "mMTC"]:
                episode_qos[s].append(metrics["avg_qos"].get(s, 0))

        results = {
            "avg_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "avg_sla_violations": float(np.mean(episode_sla)),
            "sla_violation_rate": float(np.mean(episode_sla)) / (
                self.config.get("environment", {}).get("episode_length", 500) * 3
            ),
            "avg_qos": {s: float(np.mean(v)) for s, v in episode_qos.items()},
            "action_distribution": np.bincount(
                all_actions, minlength=self.env.action_space.n
            ).tolist(),
        }

        print(f"[DQN] Eval Results: Avg Reward={results['avg_reward']:.3f} | "
              f"SLA Violations={results['avg_sla_violations']:.1f}")

        return results

    def save(self, filepath: str):
        """Save DQN model and training history."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)

        # Save training history alongside
        if self.training_history:
            import json
            history_path = filepath + "_history.json"
            with open(history_path, "w") as f:
                json.dump(self.training_history, f, indent=2, default=str)

        print(f"[DQN] Model saved to {filepath}")

    def load(self, filepath: str):
        """Load a trained DQN model."""
        self.model = DQN.load(filepath, env=self.env)
        print(f"[DQN] Model loaded from {filepath}")

        # Try loading history
        import json
        history_path = filepath + "_history.json"
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                self.training_history = json.load(f)
