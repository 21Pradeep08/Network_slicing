"""
Evaluation Module
===================
Unified evaluator for both Q-Learning and DQN agents.
Computes MAE, RMSE, throughput, latency, SLA violation metrics,
and generates comparative reports.
"""

import os
import sys
import json
import numpy as np
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.data_loader import DeepSliceDataLoader
from env.network_slice_env import NetworkSliceEnv
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent


class PolicyEvaluator:
    """
    Evaluate trained RL agents on the 5G network slicing environment.
    Computes comprehensive metrics and generates comparison tables.
    """

    SLICE_NAMES = ["eMBB", "URLLC", "mMTC"]

    def __init__(self, config: Dict):
        """
        Args:
            config: Full config dict from config.yaml.
        """
        self.config = config
        self.output_dir = config.get("output", {}).get("results_dir", "outputs/results")
        os.makedirs(self.output_dir, exist_ok=True)

    def evaluate_agent(
        self,
        env: NetworkSliceEnv,
        agent,
        agent_name: str,
        n_episodes: int = 50,
    ) -> Dict:
        """
        Run evaluation episodes and collect detailed metrics.

        Args:
            env: Environment to evaluate on.
            agent: Agent with a predict/choose_action_greedy method.
            agent_name: Name for logging.
            n_episodes: Number of evaluation episodes.

        Returns:
            Comprehensive metrics dictionary.
        """
        print(f"\n[EVAL] Evaluating {agent_name} over {n_episodes} episodes...")

        all_rewards = []
        all_sla_violations = []
        all_actions = []
        per_slice_qos = {s: [] for s in self.SLICE_NAMES}
        per_slice_latency = {s: [] for s in self.SLICE_NAMES}
        per_step_rewards = []

        for ep in range(n_episodes):
            obs, info = env.reset()
            total_reward = 0.0
            ep_step_rewards = []
            done = False

            while not done:
                # Get action from agent
                if hasattr(agent, "predict"):
                    action = agent.predict(obs, deterministic=True)
                else:
                    action = agent.choose_action_greedy(obs)

                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                ep_step_rewards.append(reward)
                all_actions.append(action)
                done = terminated or truncated

            # Collect episode metrics
            metrics = env.get_episode_metrics()
            all_rewards.append(total_reward)
            all_sla_violations.append(metrics["sla_violations"])
            per_step_rewards.append(ep_step_rewards)

            for s in self.SLICE_NAMES:
                per_slice_qos[s].append(metrics["avg_qos"].get(s, 0))
                per_slice_latency[s].append(metrics["avg_latency"].get(s, 0))

        # ── Compute aggregate metrics ────────────────────────
        rewards_arr = np.array(all_rewards)
        sla_arr = np.array(all_sla_violations)
        ep_len = self.config.get("environment", {}).get("episode_length", 500)

        results = {
            "agent": agent_name,
            "n_episodes": n_episodes,
            # Reward metrics
            "avg_reward": float(np.mean(rewards_arr)),
            "std_reward": float(np.std(rewards_arr)),
            "min_reward": float(np.min(rewards_arr)),
            "max_reward": float(np.max(rewards_arr)),
            "median_reward": float(np.median(rewards_arr)),
            # SLA metrics
            "avg_sla_violations": float(np.mean(sla_arr)),
            "total_sla_violations": int(np.sum(sla_arr)),
            "sla_violation_rate_pct": float(
                np.mean(sla_arr) / (ep_len * 3) * 100  # 3 slices per step
            ),
            # Per-slice QoS
            "per_slice_qos": {
                s: {
                    "mean": float(np.mean(per_slice_qos[s])),
                    "std": float(np.std(per_slice_qos[s])),
                }
                for s in self.SLICE_NAMES
            },
            # Per-slice latency
            "per_slice_latency": {
                s: {
                    "mean": float(np.mean(per_slice_latency[s])),
                    "std": float(np.std(per_slice_latency[s])),
                }
                for s in self.SLICE_NAMES
            },
            # Action distribution
            "action_distribution": np.bincount(
                all_actions, minlength=env.num_actions
            ).tolist(),
            # Throughput estimate (reward as proxy)
            "avg_throughput": float(np.mean(rewards_arr) / ep_len),
        }

        # ── MAE & RMSE (reward prediction vs optimal) ────────
        # Use ideal reward as baseline (all QoS perfect, no violations)
        ideal_reward = self.config.get("reward", {}).get("alpha", 1.0) * 1.0  # Max QoS
        step_rewards_flat = [r for ep in per_step_rewards for r in ep]
        errors = np.array(step_rewards_flat) - ideal_reward
        results["mae"] = float(np.mean(np.abs(errors)))
        results["rmse"] = float(np.sqrt(np.mean(errors ** 2)))

        self._print_results(results)
        return results

    def compare_agents(self, results_list: List[Dict]) -> Dict:
        """
        Generate a side-by-side comparison table of multiple agents.

        Args:
            results_list: List of evaluation result dicts.

        Returns:
            Comparison dictionary.
        """
        print(f"\n{'='*70}")
        print(f"  AGENT COMPARISON")
        print(f"{'='*70}")

        metrics_to_compare = [
            ("Avg Reward", "avg_reward"),
            ("Std Reward", "std_reward"),
            ("Avg SLA Violations", "avg_sla_violations"),
            ("SLA Violation Rate (%)", "sla_violation_rate_pct"),
            ("MAE", "mae"),
            ("RMSE", "rmse"),
            ("Avg Throughput", "avg_throughput"),
        ]

        # Header
        header = f"  {'Metric':<30}"
        for r in results_list:
            header += f" {r['agent']:<15}"
        print(header)
        print(f"  {'-'*60}")

        comparison = {}
        for name, key in metrics_to_compare:
            row = f"  {name:<30}"
            values = []
            for r in results_list:
                val = r.get(key, 0)
                row += f" {val:<15.4f}"
                values.append(val)
            print(row)
            comparison[key] = {r["agent"]: r.get(key, 0) for r in results_list}

        # Per-slice QoS comparison
        print(f"\n  {'Per-Slice QoS':<30}")
        for s in self.SLICE_NAMES:
            row = f"    {s:<28}"
            for r in results_list:
                qos = r.get("per_slice_qos", {}).get(s, {}).get("mean", 0)
                row += f" {qos:<15.4f}"
            print(row)

        print(f"{'='*70}\n")

        # Determine winner
        winners = {}
        for name, key in metrics_to_compare:
            vals = {r["agent"]: r.get(key, 0) for r in results_list}
            if key in ["avg_sla_violations", "sla_violation_rate_pct", "mae", "rmse"]:
                # Lower is better
                winners[key] = min(vals, key=vals.get)
            else:
                # Higher is better
                winners[key] = max(vals, key=vals.get)

        comparison["winners"] = winners
        print(f"  Winners: {winners}")

        # Save comparison
        comp_path = os.path.join(self.output_dir, "comparison_results.json")
        with open(comp_path, "w") as f:
            json.dump(comparison, f, indent=2)

        return comparison

    def _print_results(self, results: Dict):
        """Pretty-print evaluation results."""
        print(f"\n  +{'='*50}+")
        print(f"  | {results['agent']:^48} |")
        print(f"  +{'-'*50}+")
        print(f"  | Avg Reward:          {results['avg_reward']:>20.4f}   |")
        print(f"  | Reward Std:          {results['std_reward']:>20.4f}   |")
        print(f"  | SLA Violation Rate:  {results['sla_violation_rate_pct']:>19.2f}%   |")
        print(f"  | MAE:                 {results['mae']:>20.4f}   |")
        print(f"  | RMSE:                {results['rmse']:>20.4f}   |")
        print(f"  | Avg Throughput:      {results['avg_throughput']:>20.4f}   |")
        print(f"  +{'-'*50}+")
        for s in self.SLICE_NAMES:
            qos = results["per_slice_qos"][s]["mean"]
            lat = results["per_slice_latency"][s]["mean"]
            print(f"  | {s:>6} QoS: {qos:.4f}  Latency: {lat:.4f}       |")
        print(f"  +{'='*50}+")


def run_full_evaluation(config: Dict) -> Dict:
    """
    Load trained models and run full evaluation + comparison.

    Args:
        config: Full config dict.

    Returns:
        Comparison results.
    """
    models_dir = config.get("output", {}).get("models_dir", "outputs/models")

    # Data loader
    loader = DeepSliceDataLoader(
        csv_path=config["data"]["csv_path"],
        random_seed=config["data"].get("random_seed", 42),
    )
    loader.preprocess()

    evaluator = PolicyEvaluator(config)
    results_list = []

    # ── Evaluate Q-Learning ──────────────────────────────────
    ql_path = os.path.join(models_dir, "q_learning_agent.pkl")
    if os.path.exists(ql_path):
        env_ql = NetworkSliceEnv(data_loader=loader, config=config)
        ql_agent = QLearningAgent(config)
        ql_agent.load(ql_path)
        ql_results = evaluator.evaluate_agent(env_ql, ql_agent, "Q-Learning", n_episodes=50)
        results_list.append(ql_results)
    else:
        print(f"[EVAL] Q-Learning model not found at {ql_path}, skipping.")

    # ── Evaluate DQN ─────────────────────────────────────────
    dqn_path = os.path.join(models_dir, "dqn_agent.zip")
    if os.path.exists(dqn_path):
        env_dqn = NetworkSliceEnv(data_loader=loader, config=config)
        dqn_agent = DQNAgent(env=env_dqn, config=config)
        dqn_agent.load(os.path.join(models_dir, "dqn_agent"))
        dqn_results = evaluator.evaluate_agent(env_dqn, dqn_agent, "DQN", n_episodes=50)
        results_list.append(dqn_results)
    else:
        print(f"[EVAL] DQN model not found at {dqn_path}, skipping.")

    # ── Random baseline ──────────────────────────────────────
    class RandomAgent:
        def choose_action_greedy(self, obs):
            return np.random.randint(0, 10)

    env_rand = NetworkSliceEnv(data_loader=loader, config=config)
    rand_results = evaluator.evaluate_agent(
        env_rand, RandomAgent(), "Random", n_episodes=50
    )
    results_list.append(rand_results)

    # ── Compare ──────────────────────────────────────────────
    comparison = {}
    if len(results_list) > 1:
        comparison = evaluator.compare_agents(results_list)

    return comparison


if __name__ == "__main__":
    import yaml

    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    run_full_evaluation(cfg)
