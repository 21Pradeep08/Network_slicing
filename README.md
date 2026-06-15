# 5G Network Slicing — RL-Based Dynamic Resource Allocation

<p align="center">
  <strong>Intelligent bandwidth allocation across eMBB, URLLC, and mMTC slices using Reinforcement Learning</strong>
</p>

---

## Overview

This project implements **dynamic resource allocation** in 5G networks using **Reinforcement Learning (RL)**. Network slicing allows multiple virtual networks — **eMBB** (enhanced Mobile Broadband), **URLLC** (Ultra-Reliable Low-Latency Communications), and **mMTC** (massive Machine-Type Communications) — to coexist on a shared physical infrastructure.

We train **Q-Learning** and **Deep Q-Network (DQN)** agents on the [DeepSlice dataset](https://www.kaggle.com/datasets) (63,167 real 5G records) to learn optimal bandwidth allocation policies that:

- ✅ Maximise throughput
- ✅ Minimise latency
- ✅ Ensure SLA compliance across all slices

## Architecture

```
DeepSlice CSV (63K records)
        │
        ▼
┌─────────────────────┐
│   Data Preprocessing │  → Clean, encode, normalize, feature-engineer
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐     ┌──────────────────────────┐
│  Network Slice Env  │◄────│  RL Agent (Q-Learn/DQN)  │
│  (Gymnasium)        │────►│  Action: Bandwidth Split  │
│                     │     │  Reward: QoS - SLA Viol.  │
└─────────────────────┘     └──────────────────────────┘
          │
          ▼
┌─────────────────────┐     ┌──────────────────────────┐
│   Evaluation        │     │   Visualization          │
│   MAE, RMSE, SLA%   │     │   7 Plot Types           │
└─────────────────────┘     └──────────────────────────┘
          │
          ▼
┌─────────────────────┐
│   FastAPI Backend    │  → REST API for inference
└─────────────────────┘
```

## Project Structure

```
5g_ai/
├── configs/config.yaml         # All hyperparameters & SLA targets
├── data/
│   ├── __init__.py
│   └── data_loader.py          # DeepSlice preprocessing
├── env/
│   ├── __init__.py
│   └── network_slice_env.py    # Custom Gymnasium environment
├── agents/
│   ├── __init__.py
│   ├── q_learning_agent.py     # Tabular Q-Learning
│   └── dqn_agent.py            # DQN (Stable-Baselines3)
├── training/
│   ├── __init__.py
│   ├── train_qlearning.py      # Q-Learning training loop
│   └── train_dqn.py            # DQN training loop
├── evaluation/
│   ├── __init__.py
│   └── evaluator.py            # Policy evaluation & comparison
├── visualization/
│   ├── __init__.py
│   └── plots.py                # 7 plot types + dashboard
├── api/
│   └── main.py                 # FastAPI backend
├── outputs/
│   ├── models/                 # Saved agents
│   ├── plots/                  # Generated visualizations
│   ├── logs/                   # TensorBoard logs
│   └── results/                # JSON metrics
├── main.py                     # CLI entry point
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline

```bash
python main.py all
```

This runs: **preprocess → train Q-Learning → train DQN → evaluate → visualize**

### 3. Individual Commands

```bash
python main.py preprocess    # Load & preprocess data
python main.py train-ql      # Train Q-Learning (5000 episodes)
python main.py train-dqn     # Train DQN (100K timesteps)
python main.py evaluate      # Evaluate + compare agents
python main.py visualize     # Generate all plots
python main.py serve         # Start FastAPI at :8000
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| RL Algorithms | Q-Learning, DQN |
| Frameworks | NumPy, Stable-Baselines3, Gymnasium |
| Deep Learning | PyTorch |
| Data | DeepSlice dataset, Pandas |
| Visualization | Matplotlib, TensorBoard |
| API | FastAPI, Uvicorn |
| Containerization | Docker |

## Dataset

The **DeepSlice** dataset contains 63,167 real 5G network records across three slice types:

| Slice | Records | Use Cases | Packet Loss | Delay |
|-------|---------|-----------|-------------|-------|
| **eMBB** | 33,599 | Smartphone, AR/VR | 0.01 | 100ms |
| **mMTC** | 14,784 | IoT Devices | 0.01 | 300ms |
| **URLLC** | 14,784 | Healthcare, Safety | 1e-6 | 10ms |

## RL Formulation

### State Space (15-dimensional)
- Traffic load per slice (3)
- Latency per slice (3)
- Bandwidth utilization per slice (3)
- Packet loss per slice (3)
- Temporal features: hour_sin, hour_cos, day_sin (3)

### Action Space (10 discrete actions)
Each action represents a bandwidth allocation profile `(eMBB%, URLLC%, mMTC%)`.

### Reward Function
```
r = α · QoS_score - β · latency_penalty - γ · SLA_violations
```
Where α=1.0, β=0.5, γ=2.0

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| GET | `/api/metrics` | Training metrics |
| GET | `/api/allocation` | Bandwidth profiles |
| POST | `/api/predict` | Optimal action prediction |
| GET | `/api/comparison` | Q-Learning vs DQN |
| GET | `/api/slices` | Slice SLA info |

## Docker

```bash
docker build -t 5g-slicing-rl .
docker run -p 8000:8000 5g-slicing-rl
```

## TensorBoard

```bash
tensorboard --logdir outputs/logs/dqn_tensorboard
```

## License

MIT License
