"""
DQN Training Loop
===================
Trains the Deep Q-Network agent on the 5G network slicing environment
using Stable-Baselines3. Supports TensorBoard logging.
"""

import os
import sys
import json
import time
import numpy as np
from typing import Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.data_loader import DeepSliceDataLoader
from env.network_slice_env import NetworkSliceEnv
from agents.dqn_agent import DQNAgent


def train_dqn(config: Dict, verbose: bool = True) -> Dict:
    """
    Train a DQN agent on the NetworkSliceEnv.

    Args:
        config: Full config dict from config.yaml.
        verbose: Print progress.

    Returns:
        Training results dictionary.
    """
    # ── Setup ────────────────────────────────────────────────
    dqn_cfg = config.get("dqn", {})
    output_cfg = config.get("output", {})
    total_timesteps = dqn_cfg.get("total_timesteps", 100000)

    # Data loader
    loader = DeepSliceDataLoader(
        csv_path=config["data"]["csv_path"],
        random_seed=config["data"].get("random_seed", 42),
    )
    loader.preprocess()

    # Environment
    env = NetworkSliceEnv(data_loader=loader, config=config)

    print(f"\n{'='*60}")
    print(f"  DQN TRAINING (Stable-Baselines3)")
    print(f"  Total Timesteps: {total_timesteps}")
    print(f"  Learning Rate: {dqn_cfg.get('learning_rate', 0.0003)}")
    print(f"  Buffer Size: {dqn_cfg.get('buffer_size', 50000)}")
    print(f"  Network: {dqn_cfg.get('net_arch', [256, 128, 64])}")
    print(f"{'='*60}\n")

    # Agent
    start_time = time.time()
    agent = DQNAgent(env=env, config=config)

    # ── Train ────────────────────────────────────────────────
    agent.train(total_timesteps=total_timesteps)

    # ── Evaluate ─────────────────────────────────────────────
    eval_env = NetworkSliceEnv(data_loader=loader, config=config)
    eval_results = agent.evaluate(eval_env, n_episodes=20)

    # ── Save model ───────────────────────────────────────────
    models_dir = output_cfg.get("models_dir", "outputs/models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "dqn_agent")
    agent.save(model_path)

    # ── Compile results ──────────────────────────────────────
    total_time = time.time() - start_time
    training_history = agent.training_history or {}

    results = {
        "agent": "DQN",
        "total_timesteps": total_timesteps,
        "training_time_seconds": total_time,
        "num_episodes_trained": len(training_history.get("rewards", [])),
        "avg_reward_last_50": float(np.mean(training_history.get("rewards", [0])[-50:])),
        "avg_sla_violations_last_50": float(np.mean(training_history.get("sla_violations", [0])[-50:])),
        "eval_results": eval_results,
        "training_history": training_history,
    }

    # Save results JSON
    results_dir = output_cfg.get("results_dir", "outputs/results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "dqn_results.json")

    serializable = {k: v for k, v in results.items() if k != "training_history"}
    serializable["training_history"] = {
        "rewards": [float(x) for x in training_history.get("rewards", [])],
        "sla_violations": [int(x) for x in training_history.get("sla_violations", [])],
        "episode_lengths": [int(x) for x in training_history.get("episode_lengths", [])],
    }
    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  DQN TRAINING COMPLETE")
    print(f"  Episodes: {results['num_episodes_trained']}")
    print(f"  Avg Reward (last 50): {results['avg_reward_last_50']:.3f}")
    print(f"  Eval Avg Reward: {eval_results['avg_reward']:.3f}")
    print(f"  Training time: {total_time:.1f}s")
    print(f"{'='*60}\n")

    return results


if __name__ == "__main__":
    import yaml

    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    train_dqn(cfg)
