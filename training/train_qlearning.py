"""
Q-Learning Training Loop
==========================
Trains the tabular Q-Learning agent on the 5G network slicing environment.
Logs per-episode metrics: rewards, SLA violations, epsilon decay,
Q-table growth.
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
from agents.q_learning_agent import QLearningAgent


def train_qlearning(config: Dict, verbose: bool = True) -> Dict:
    """
    Train a Q-Learning agent on the NetworkSliceEnv.

    Args:
        config: Full config dict from config.yaml.
        verbose: Print progress every N episodes.

    Returns:
        Training results dictionary.
    """
    # ── Setup ────────────────────────────────────────────────
    ql_cfg = config.get("q_learning", {})
    output_cfg = config.get("output", {})
    num_episodes = ql_cfg.get("episodes", 5000)

    # Data loader
    loader = DeepSliceDataLoader(
        csv_path=config["data"]["csv_path"],
        random_seed=config["data"].get("random_seed", 42),
    )
    loader.preprocess()

    # Environment
    env = NetworkSliceEnv(data_loader=loader, config=config)

    # Agent
    agent = QLearningAgent(config)

    # ── Training loop ────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Q-LEARNING TRAINING")
    print(f"  Episodes: {num_episodes}")
    print(f"  alpha={agent.alpha}, gamma={agent.gamma}, eps0={agent.epsilon}")
    print(f"  State bins: {agent.num_bins}, Actions: {agent.num_actions}")
    print(f"{'='*60}\n")

    best_reward = float("-inf")
    start_time = time.time()

    # Per-episode tracking for detailed analysis
    all_qos = {"eMBB": [], "URLLC": [], "mMTC": []}
    all_latency = {"eMBB": [], "URLLC": [], "mMTC": []}

    for episode in range(num_episodes):
        obs, info = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            # Choose action
            action = agent.choose_action(obs)

            # Execute
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Update Q-table
            agent.update(obs, action, reward, next_obs, done)

            obs = next_obs
            total_reward += reward

        # Decay epsilon
        agent.decay_epsilon()

        # Get episode metrics
        metrics = env.get_episode_metrics()
        agent.log_episode(total_reward, metrics["sla_violations"])

        for s in ["eMBB", "URLLC", "mMTC"]:
            all_qos[s].append(metrics["avg_qos"].get(s, 0))
            all_latency[s].append(metrics["avg_latency"].get(s, 0))

        # Track best
        if total_reward > best_reward:
            best_reward = total_reward

        # Progress logging
        if verbose and (episode + 1) % 100 == 0:
            recent_rewards = agent.training_history["rewards"][-100:]
            recent_sla = agent.training_history["sla_violations"][-100:]
            elapsed = time.time() - start_time
            print(
                f"  Episode {episode+1:5d}/{num_episodes} | "
                f"Avg Reward: {np.mean(recent_rewards):8.3f} | "
                f"Best: {best_reward:8.3f} | "
                f"eps: {agent.epsilon:.4f} | "
                f"SLA Viol: {np.mean(recent_sla):5.1f} | "
                f"Q-table: {len(agent.q_table):6d} | "
                f"Time: {elapsed:.0f}s"
            )

    # ── Save model ───────────────────────────────────────────
    models_dir = output_cfg.get("models_dir", "outputs/models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "q_learning_agent.pkl")
    agent.save(model_path)

    # ── Compile results ──────────────────────────────────────
    total_time = time.time() - start_time
    results = {
        "agent": "Q-Learning",
        "episodes": num_episodes,
        "training_time_seconds": total_time,
        "final_epsilon": agent.epsilon,
        "best_reward": float(best_reward),
        "avg_reward_last_100": float(np.mean(agent.training_history["rewards"][-100:])),
        "avg_sla_violations_last_100": float(np.mean(agent.training_history["sla_violations"][-100:])),
        "q_table_size": len(agent.q_table),
        "policy_stats": agent.get_policy_stats(),
        "training_history": agent.training_history,
        "per_slice_qos": {s: [float(x) for x in v] for s, v in all_qos.items()},
        "per_slice_latency": {s: [float(x) for x in v] for s, v in all_latency.items()},
    }

    # Save results JSON
    results_dir = output_cfg.get("results_dir", "outputs/results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "q_learning_results.json"), "w") as f:
        # Convert non-serializable items
        serializable = {k: v for k, v in results.items() if k != "training_history"}
        serializable["training_history"] = {
            "rewards": [float(x) for x in results["training_history"]["rewards"]],
            "epsilon_values": [float(x) for x in results["training_history"]["epsilon_values"]],
            "sla_violations": [int(x) for x in results["training_history"]["sla_violations"]],
            "q_table_size": [int(x) for x in results["training_history"]["q_table_size"]],
        }
        json.dump(serializable, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Best Reward: {best_reward:.3f}")
    print(f"  Avg Reward (last 100): {results['avg_reward_last_100']:.3f}")
    print(f"  Q-table size: {len(agent.q_table)}")
    print(f"  Training time: {total_time:.1f}s")
    print(f"{'='*60}\n")

    return results


if __name__ == "__main__":
    import yaml

    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    train_qlearning(cfg)
