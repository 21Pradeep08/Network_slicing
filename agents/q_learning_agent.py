"""
Tabular Q-Learning Agent
==========================
Implements classic Q-Learning with state discretization for the
5G network slice bandwidth allocation problem.

State discretization: continuous 15-dim state → binned discrete hash
ε-greedy exploration with exponential decay.
"""

import numpy as np
import pickle
import os
from collections import defaultdict
from typing import Dict, Tuple, Optional


class QLearningAgent:
    """
    Tabular Q-Learning agent with state discretization.

    The continuous 15-dimensional state vector is discretized into bins
    to create a hashable key for the Q-table lookup.
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: Full config dict (from config.yaml).
        """
        ql_cfg = config.get("q_learning", {})
        env_cfg = config.get("environment", {})

        self.num_actions = env_cfg.get("num_actions", 10)
        self.state_dim = env_cfg.get("state_dim", 15)
        self.num_bins = ql_cfg.get("state_bins", 8)

        # Hyperparameters
        self.alpha = ql_cfg.get("alpha", 0.1)          # Learning rate
        self.gamma = ql_cfg.get("gamma", 0.99)          # Discount factor
        self.epsilon = ql_cfg.get("epsilon_start", 1.0)
        self.epsilon_min = ql_cfg.get("epsilon_end", 0.01)
        self.epsilon_decay = ql_cfg.get("epsilon_decay", 0.995)

        # Q-table: state_key → action values
        self.q_table: Dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros(self.num_actions)
        )

        # Bin edges for discretization
        self.bin_edges = np.linspace(0.0, 1.0, self.num_bins + 1)

        # Training metrics
        self.training_history = {
            "rewards": [],
            "epsilon_values": [],
            "sla_violations": [],
            "q_table_size": [],
        }

    def discretize_state(self, state: np.ndarray) -> str:
        """
        Convert continuous state vector to a discrete hashable string.

        Args:
            state: 15-dim continuous state vector in [0, 1].

        Returns:
            String key for Q-table lookup.
        """
        # Clip to valid range
        state = np.clip(state, 0.0, 1.0)

        # Digitize each dimension
        bins = np.digitize(state, self.bin_edges[1:-1])  # Returns bin indices

        # Create hashable key
        return str(tuple(bins))

    def choose_action(self, state: np.ndarray) -> int:
        """
        Select action using ε-greedy policy.

        Args:
            state: Continuous state vector.

        Returns:
            Action index.
        """
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.num_actions)

        state_key = self.discretize_state(state)
        q_values = self.q_table[state_key]
        return int(np.argmax(q_values))

    def choose_action_greedy(self, state: np.ndarray) -> int:
        """
        Select action greedily (no exploration) for evaluation.

        Args:
            state: Continuous state vector.

        Returns:
            Action index.
        """
        state_key = self.discretize_state(state)
        q_values = self.q_table[state_key]
        return int(np.argmax(q_values))

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float:
        """
        Q-Learning update rule:
        Q(s,a) = Q(s,a) + α * [r + γ * max_a' Q(s',a') - Q(s,a)]

        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state after action.
            done: Whether episode terminated.

        Returns:
            TD error (for monitoring).
        """
        state_key = self.discretize_state(state)
        next_key = self.discretize_state(next_state)

        current_q = self.q_table[state_key][action]

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_key])

        td_error = target - current_q
        self.q_table[state_key][action] += self.alpha * td_error

        return td_error

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def log_episode(self, reward: float, sla_violations: int):
        """Log episode metrics."""
        self.training_history["rewards"].append(reward)
        self.training_history["epsilon_values"].append(self.epsilon)
        self.training_history["sla_violations"].append(sla_violations)
        self.training_history["q_table_size"].append(len(self.q_table))

    def save(self, filepath: str):
        """Save Q-table and training history."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "q_table": dict(self.q_table),
            "training_history": self.training_history,
            "epsilon": self.epsilon,
            "config": {
                "alpha": self.alpha,
                "gamma": self.gamma,
                "num_bins": self.num_bins,
                "num_actions": self.num_actions,
            },
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        print(f"[Q-LEARN] Saved model to {filepath} (Q-table size: {len(self.q_table)})")

    def load(self, filepath: str):
        """Load Q-table and training history."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        # Restore Q-table as defaultdict
        self.q_table = defaultdict(lambda: np.zeros(self.num_actions))
        self.q_table.update(data["q_table"])
        self.training_history = data.get("training_history", self.training_history)
        self.epsilon = data.get("epsilon", self.epsilon_min)
        print(f"[Q-LEARN] Loaded model from {filepath} (Q-table size: {len(self.q_table)})")

    def get_policy_stats(self) -> Dict:
        """Return statistics about the learned policy."""
        if not self.q_table:
            return {"q_table_size": 0}

        all_q = np.array([v for v in self.q_table.values()])
        return {
            "q_table_size": len(self.q_table),
            "avg_q_value": float(np.mean(all_q)),
            "max_q_value": float(np.max(all_q)),
            "min_q_value": float(np.min(all_q)),
            "action_distribution": np.bincount(
                [np.argmax(v) for v in self.q_table.values()],
                minlength=self.num_actions,
            ).tolist(),
        }
