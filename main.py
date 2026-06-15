"""
5G Network Slicing — RL Resource Allocation
=============================================
Master entry point for the full pipeline.

Usage:
    python main.py preprocess    # Load & preprocess data
    python main.py train-ql      # Train Q-Learning agent
    python main.py train-dqn     # Train DQN agent
    python main.py evaluate      # Run evaluation + generate plots
    python main.py visualize     # Generate plots from saved results
    python main.py serve         # Start FastAPI server
    python main.py all           # Run full pipeline (preprocess → train → evaluate → visualize)
"""

import os
import sys
import argparse
import yaml

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def load_config() -> dict:
    """Load configuration from YAML."""
    config_path = os.path.join(PROJECT_ROOT, "configs", "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    print(f"[MAIN] Loaded config from {config_path}")
    return config


def cmd_preprocess(config: dict):
    """Preprocess the DeepSlice dataset."""
    from data.data_loader import DeepSliceDataLoader

    loader = DeepSliceDataLoader(
        csv_path=config["data"]["csv_path"],
        random_seed=config["data"].get("random_seed", 42),
    )
    df = loader.preprocess()
    loader.get_summary_stats()

    print(f"\n[MAIN] Dataset shape: {df.shape}")
    print(f"[MAIN] Columns: {list(df.columns)}")
    print(f"[MAIN] Slice type distribution:")
    print(df["slice_type"].value_counts().to_string())


def cmd_train_ql(config: dict):
    """Train Q-Learning agent."""
    from training.train_qlearning import train_qlearning

    results = train_qlearning(config)
    return results


def cmd_train_dqn(config: dict):
    """Train DQN agent."""
    from training.train_dqn import train_dqn

    results = train_dqn(config)
    return results


def cmd_evaluate(config: dict):
    """Run evaluation on trained agents."""
    from evaluation.evaluator import run_full_evaluation

    comparison = run_full_evaluation(config)
    return comparison


def cmd_visualize(config: dict):
    """Generate all visualization plots."""
    from visualization.plots import generate_all_plots

    generate_all_plots(config)


def cmd_serve(config: dict):
    """Start the FastAPI server."""
    import uvicorn

    host = config.get("api", {}).get("host", "0.0.0.0")
    port = config.get("api", {}).get("port", 8000)

    print(f"\n[MAIN] Starting API server at http://{host}:{port}")
    print(f"[MAIN] Docs: http://localhost:{port}/docs")

    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=False,
    )


def cmd_all(config: dict):
    """Run the full pipeline."""
    print("\n" + "=" * 60)
    print("  5G NETWORK SLICING - FULL PIPELINE")
    print("=" * 60)

    # Step 1: Preprocess
    print("\n> Step 1/5: Preprocessing data...")
    cmd_preprocess(config)

    # Step 2: Train Q-Learning
    print("\n> Step 2/5: Training Q-Learning agent...")
    cmd_train_ql(config)

    # Step 3: Train DQN
    print("\n> Step 3/5: Training DQN agent...")
    cmd_train_dqn(config)

    # Step 4: Evaluate
    print("\n> Step 4/5: Running evaluation...")
    cmd_evaluate(config)

    # Step 5: Visualize
    print("\n> Step 5/5: Generating visualizations...")
    cmd_visualize(config)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print(f"  Models: {config['output']['models_dir']}/")
    print(f"  Plots:  {config['output']['plots_dir']}/")
    print(f"  Results: {config['output']['results_dir']}/")
    print("=" * 60 + "\n")


def main():
    """Parse CLI arguments and dispatch."""
    parser = argparse.ArgumentParser(
        description="5G Network Slicing — RL Resource Allocation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  preprocess    Load & preprocess the DeepSlice dataset
  train-ql      Train Q-Learning agent (tabular)
  train-dqn     Train DQN agent (Stable-Baselines3)
  evaluate      Evaluate trained agents + comparison
  visualize     Generate plots from saved results
  serve         Start FastAPI inference server
  all           Run full pipeline end-to-end
        """,
    )

    parser.add_argument(
        "command",
        choices=["preprocess", "train-ql", "train-dqn", "evaluate", "visualize", "serve", "all"],
        help="Command to run",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML (default: configs/config.yaml)",
    )

    args = parser.parse_args()

    # Load config
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = load_config()

    # Create output directories
    for dir_key in ["models_dir", "plots_dir", "logs_dir", "results_dir"]:
        dir_path = config.get("output", {}).get(dir_key, f"outputs/{dir_key}")
        os.makedirs(dir_path, exist_ok=True)

    # Dispatch
    commands = {
        "preprocess": cmd_preprocess,
        "train-ql": cmd_train_ql,
        "train-dqn": cmd_train_dqn,
        "evaluate": cmd_evaluate,
        "visualize": cmd_visualize,
        "serve": cmd_serve,
        "all": cmd_all,
    }

    commands[args.command](config)


if __name__ == "__main__":
    main()
