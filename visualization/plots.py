"""
Visualization Module
======================
Generate comprehensive Matplotlib plots for training metrics,
evaluation results, and per-slice analysis.

Plots:
1. Reward convergence (Q-Learning vs DQN)
2. Per-slice bandwidth allocation over time
3. SLA violation heatmap
4. Latency distribution per slice
5. QoS radar chart
6. Action distribution histogram
7. Training loss / epsilon decay
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Style Configuration ──────────────────────────────────────
COLORS = {
    "eMBB": "#4FC3F7",     # Light blue
    "URLLC": "#FF7043",    # Orange
    "mMTC": "#66BB6A",     # Green
    "q_learning": "#AB47BC",  # Purple
    "dqn": "#29B6F6",      # Blue
    "random": "#BDBDBD",   # Grey
    "bg": "#1A1A2E",
    "fg": "#E0E0E0",
    "grid": "#2C2C4A",
    "accent": "#E94560",
}

SLICE_NAMES = ["eMBB", "URLLC", "mMTC"]


def setup_style():
    """Apply a premium dark theme to all plots."""
    plt.rcParams.update({
        "figure.facecolor": COLORS["bg"],
        "axes.facecolor": "#16213E",
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["fg"],
        "text.color": COLORS["fg"],
        "xtick.color": COLORS["fg"],
        "ytick.color": COLORS["fg"],
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.3,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.facecolor": "#16213E",
        "legend.edgecolor": COLORS["grid"],
        "legend.fontsize": 10,
    })


def smooth(data: List[float], window: int = 50) -> np.ndarray:
    """Apply moving average smoothing."""
    if len(data) < window:
        return np.array(data)
    kernel = np.ones(window) / window
    smoothed = np.convolve(data, kernel, mode="valid")
    return smoothed


def plot_reward_convergence(
    ql_rewards: List[float],
    dqn_rewards: List[float],
    save_path: str,
    window: int = 50,
):
    """
    Plot 1: Reward convergence curves for Q-Learning and DQN.
    Shows raw rewards (faded) and smoothed curves.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(14, 6))

    # Q-Learning
    if ql_rewards:
        ax.plot(ql_rewards, alpha=0.15, color=COLORS["q_learning"], linewidth=0.5)
        ql_smooth = smooth(ql_rewards, window)
        ax.plot(
            range(window - 1, len(ql_rewards)),
            ql_smooth,
            color=COLORS["q_learning"],
            linewidth=2.5,
            label=f"Q-Learning (final: {ql_smooth[-1]:.2f})",
        )

    # DQN
    if dqn_rewards:
        ax.plot(dqn_rewards, alpha=0.15, color=COLORS["dqn"], linewidth=0.5)
        dqn_smooth = smooth(dqn_rewards, window)
        ax.plot(
            range(window - 1, len(dqn_rewards)),
            dqn_smooth,
            color=COLORS["dqn"],
            linewidth=2.5,
            label=f"DQN (final: {dqn_smooth[-1]:.2f})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Episode Reward")
    ax.set_title("Reward Convergence: Q-Learning vs DQN", fontweight="bold", fontsize=16)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def plot_bandwidth_allocation(
    allocation_history: List[tuple],
    save_path: str,
    title: str = "Bandwidth Allocation Over Time",
):
    """
    Plot 2: Stacked area chart of bandwidth allocation per slice.
    """
    setup_style()

    if not allocation_history:
        print("[VIZ] No allocation history to plot.")
        return

    allocs = np.array(allocation_history)
    steps = range(len(allocs))

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.stackplot(
        steps,
        allocs[:, 0],  # eMBB
        allocs[:, 1],  # URLLC
        allocs[:, 2],  # mMTC
        labels=SLICE_NAMES,
        colors=[COLORS["eMBB"], COLORS["URLLC"], COLORS["mMTC"]],
        alpha=0.85,
    )

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Bandwidth Allocation (%)")
    ax.set_title(title, fontweight="bold", fontsize=16)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def plot_sla_violations_heatmap(
    sla_violations_per_episode: List[int],
    save_path: str,
    episodes_per_row: int = 100,
):
    """
    Plot 3: SLA violation heatmap across episodes.
    """
    setup_style()

    if not sla_violations_per_episode:
        print("[VIZ] No SLA data to plot.")
        return

    data = np.array(sla_violations_per_episode)
    n_rows = max(1, len(data) // episodes_per_row)
    # Trim to fit grid
    trim_len = n_rows * episodes_per_row
    data_grid = data[:trim_len].reshape(n_rows, episodes_per_row)

    fig, ax = plt.subplots(figsize=(14, max(3, n_rows * 0.3)))

    im = ax.imshow(
        data_grid,
        aspect="auto",
        cmap="YlOrRd",
        interpolation="nearest",
    )

    ax.set_xlabel("Episode (within block)")
    ax.set_ylabel("Block")
    ax.set_title("SLA Violations Heatmap", fontweight="bold", fontsize=16)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("SLA Violations per Episode")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def plot_latency_distribution(
    per_slice_latency: Dict[str, List[float]],
    save_path: str,
):
    """
    Plot 4: Box plots of latency distribution per slice.
    """
    setup_style()

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)

    for idx, (slice_name, color) in enumerate(zip(SLICE_NAMES, [COLORS["eMBB"], COLORS["URLLC"], COLORS["mMTC"]])):
        data = per_slice_latency.get(slice_name, [0])
        bp = axes[idx].boxplot(
            data,
            patch_artist=True,
            boxprops=dict(facecolor=color, alpha=0.7),
            medianprops=dict(color="white", linewidth=2),
            whiskerprops=dict(color=COLORS["fg"]),
            capprops=dict(color=COLORS["fg"]),
            flierprops=dict(markerfacecolor=color, marker="o", markersize=3),
        )
        axes[idx].set_title(slice_name, fontweight="bold", color=color)
        axes[idx].set_ylabel("Normalized Latency" if idx == 0 else "")
        axes[idx].grid(True, alpha=0.2)

    fig.suptitle("Latency Distribution per Slice", fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def plot_qos_radar(
    agent_results: List[Dict],
    save_path: str,
):
    """
    Plot 5: QoS radar chart comparing agents across slices.
    """
    setup_style()

    categories = ["eMBB QoS", "URLLC QoS", "mMTC QoS",
                   "Reward", "1-SLA Rate"]
    num_vars = len(categories)

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_facecolor("#16213E")

    agent_colors = [COLORS["q_learning"], COLORS["dqn"], COLORS["random"]]

    for idx, results in enumerate(agent_results):
        values = [
            results.get("per_slice_qos", {}).get("eMBB", {}).get("mean", 0),
            results.get("per_slice_qos", {}).get("URLLC", {}).get("mean", 0),
            results.get("per_slice_qos", {}).get("mMTC", {}).get("mean", 0),
            max(0, results.get("avg_reward", 0) / 2),  # Normalize to ~0-1
            1 - results.get("sla_violation_rate_pct", 0) / 100,
        ]
        values += values[:1]  # Close polygon

        color = agent_colors[idx % len(agent_colors)]
        ax.plot(angles, values, "o-", linewidth=2, color=color,
                label=results.get("agent", f"Agent {idx}"))
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10)
    ax.set_ylim(0, 1.2)
    ax.set_title("QoS Radar: Agent Comparison", fontweight="bold", fontsize=16, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def plot_action_distribution(
    action_counts: List[int],
    save_path: str,
    agent_name: str = "Agent",
):
    """
    Plot 6: Action distribution histogram.
    """
    setup_style()
    from env.network_slice_env import NetworkSliceEnv

    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(action_counts))
    total = sum(action_counts) if action_counts else 1
    pcts = [c / total * 100 for c in action_counts]

    bars = ax.bar(
        x, pcts,
        color=[
            COLORS["eMBB"] if i < 3 else COLORS["URLLC"] if i < 5
            else COLORS["mMTC"] if i < 8 else COLORS["accent"]
            for i in x
        ],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )

    # Add labels
    labels = [
        f"({p[0]},{p[1]},{p[2]})"
        for p in NetworkSliceEnv.ACTION_PROFILES
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)

    for bar, pct in zip(bars, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Action (eMBB%, URLLC%, mMTC%)")
    ax.set_ylabel("Frequency (%)")
    ax.set_title(f"Action Distribution — {agent_name}", fontweight="bold", fontsize=16)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def plot_epsilon_decay(
    epsilon_values: List[float],
    save_path: str,
):
    """
    Plot 7: Epsilon decay curve for Q-Learning.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        epsilon_values,
        color=COLORS["accent"],
        linewidth=2,
    )
    ax.axhline(y=0.01, color=COLORS["fg"], linestyle="--", alpha=0.5, label="ε_min = 0.01")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon (ε)")
    ax.set_title("Exploration Rate Decay", fontweight="bold", fontsize=16)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def plot_training_summary_dashboard(
    ql_results: Optional[Dict],
    dqn_results: Optional[Dict],
    save_path: str,
):
    """
    Combined 2×3 dashboard plot showing all key metrics.
    """
    setup_style()
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

    # ── 1. Reward convergence ────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0:2])
    if ql_results and "training_history" in ql_results:
        ql_r = ql_results["training_history"]["rewards"]
        ax1.plot(ql_r, alpha=0.1, color=COLORS["q_learning"])
        ql_s = smooth(ql_r)
        ax1.plot(range(49, len(ql_r)), ql_s, color=COLORS["q_learning"],
                 linewidth=2, label="Q-Learning")
    if dqn_results and "training_history" in dqn_results:
        dqn_r = dqn_results["training_history"]["rewards"]
        ax1.plot(dqn_r, alpha=0.1, color=COLORS["dqn"])
        dqn_s = smooth(dqn_r)
        ax1.plot(range(49, len(dqn_r)), dqn_s, color=COLORS["dqn"],
                 linewidth=2, label="DQN")
    ax1.set_title("Reward Convergence", fontweight="bold")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.legend()
    ax1.grid(True, alpha=0.2)

    # ── 2. SLA violations ────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    agents_data = []
    labels = []
    colors = []
    if ql_results:
        agents_data.append(ql_results.get("avg_sla_violations_last_100",
                                          ql_results.get("avg_sla_violations", 0)))
        labels.append("Q-Learn")
        colors.append(COLORS["q_learning"])
    if dqn_results:
        agents_data.append(dqn_results.get("avg_sla_violations_last_50",
                                           dqn_results.get("avg_sla_violations", 0)))
        labels.append("DQN")
        colors.append(COLORS["dqn"])
    if agents_data:
        ax2.bar(labels, agents_data, color=colors, alpha=0.85, edgecolor="white")
        ax2.set_title("Avg SLA Violations", fontweight="bold")
        ax2.grid(True, alpha=0.2, axis="y")

    # ── 3. Per-slice QoS comparison ──────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    x = np.arange(3)
    width = 0.3
    offset = 0
    if ql_results and "per_slice_qos" in ql_results:
        ql_qos = [np.mean(ql_results["per_slice_qos"].get(s, [0])) for s in SLICE_NAMES]
        ax3.bar(x - width/2, ql_qos, width, label="Q-Learning",
                color=COLORS["q_learning"], alpha=0.85)
        offset = 1
    if dqn_results and "eval_results" in dqn_results:
        dqn_qos = [dqn_results["eval_results"].get("per_slice_qos", {}).get(s, {}).get("mean", 0) for s in SLICE_NAMES]
        ax3.bar(x + width/2, dqn_qos, width, label="DQN",
                color=COLORS["dqn"], alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels(SLICE_NAMES)
    ax3.set_title("Per-Slice QoS", fontweight="bold")
    ax3.legend()
    ax3.grid(True, alpha=0.2, axis="y")

    # ── 4. Action distribution (Q-Learning) ──────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    if ql_results and "policy_stats" in ql_results:
        dist = ql_results["policy_stats"].get("action_distribution", [])
        if dist:
            total = sum(dist)
            pcts = [d/total*100 if total > 0 else 0 for d in dist]
            ax4.bar(range(len(pcts)), pcts,
                    color=COLORS["q_learning"], alpha=0.85, edgecolor="white")
            ax4.set_xlabel("Action ID")
            ax4.set_ylabel("Frequency (%)")
    ax4.set_title("Q-Learning Action Distribution", fontweight="bold")
    ax4.grid(True, alpha=0.2, axis="y")

    # ── 5. Epsilon decay ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    if ql_results and "training_history" in ql_results:
        eps = ql_results["training_history"].get("epsilon_values", [])
        if eps:
            ax5.plot(eps, color=COLORS["accent"], linewidth=2)
            ax5.axhline(y=0.01, color=COLORS["fg"], linestyle="--", alpha=0.5)
    ax5.set_title("Exploration Decay (ε)", fontweight="bold")
    ax5.set_xlabel("Episode")
    ax5.grid(True, alpha=0.2)

    fig.suptitle(
        "5G Network Slicing — RL Training Dashboard",
        fontsize=20,
        fontweight="bold",
        color=COLORS["accent"],
        y=0.98,
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved: {save_path}")


def generate_all_plots(config: Dict):
    """
    Load training results and generate all visualization plots.

    Args:
        config: Full config dict.
    """
    results_dir = config.get("output", {}).get("results_dir", "outputs/results")
    plots_dir = config.get("output", {}).get("plots_dir", "outputs/plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Load results
    ql_results = None
    dqn_results = None

    ql_path = os.path.join(results_dir, "q_learning_results.json")
    if os.path.exists(ql_path):
        with open(ql_path, "r") as f:
            ql_results = json.load(f)
        print(f"[VIZ] Loaded Q-Learning results from {ql_path}")

    dqn_path = os.path.join(results_dir, "dqn_results.json")
    if os.path.exists(dqn_path):
        with open(dqn_path, "r") as f:
            dqn_results = json.load(f)
        print(f"[VIZ] Loaded DQN results from {dqn_path}")

    if not ql_results and not dqn_results:
        print("[VIZ] No results found. Run training first.")
        return

    # ── Generate each plot ───────────────────────────────────
    ql_rewards = ql_results["training_history"]["rewards"] if ql_results else []
    dqn_rewards = dqn_results["training_history"]["rewards"] if dqn_results else []

    # Plot 1: Reward convergence
    plot_reward_convergence(
        ql_rewards, dqn_rewards,
        os.path.join(plots_dir, "reward_convergence.png")
    )

    # Plot 3: SLA violations heatmap
    if ql_results:
        sla_data = ql_results["training_history"].get("sla_violations", [])
        plot_sla_violations_heatmap(
            sla_data,
            os.path.join(plots_dir, "sla_violations_heatmap.png")
        )

    # Plot 4: Latency distribution
    if ql_results and "per_slice_latency" in ql_results:
        plot_latency_distribution(
            ql_results["per_slice_latency"],
            os.path.join(plots_dir, "latency_distribution.png")
        )

    # Plot 6: Action distribution
    if ql_results and "policy_stats" in ql_results:
        plot_action_distribution(
            ql_results["policy_stats"].get("action_distribution", []),
            os.path.join(plots_dir, "action_distribution_ql.png"),
            "Q-Learning"
        )

    # Plot 7: Epsilon decay
    if ql_results:
        plot_epsilon_decay(
            ql_results["training_history"].get("epsilon_values", []),
            os.path.join(plots_dir, "epsilon_decay.png")
        )

    # Dashboard
    plot_training_summary_dashboard(
        ql_results, dqn_results,
        os.path.join(plots_dir, "training_dashboard.png")
    )

    print(f"\n[VIZ] All plots saved to {plots_dir}/")


if __name__ == "__main__":
    import yaml

    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    generate_all_plots(cfg)
