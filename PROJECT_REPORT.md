# Title

Intelligent Bandwidth Allocation Across eMBB, URLLC, and mMTC Slices using Reinforcement Learning

# Abstract

This project addresses the challenge of static resource allocation in telecommunication networks, which often fails during unexpected traffic spikes. We propose and implement an intelligent, dynamic resource allocation engine for 5G Network Slicing using Reinforcement Learning (RL). By leveraging a Deep Q-Network (DQN) and Tabular Q-Learning, we train agents on 63,167 real 5G records from the DeepSlice dataset to optimize bandwidth distribution across three primary virtual network slices: eMBB, URLLC, and mMTC. The results demonstrate that the DQN agent significantly outperforms traditional static baselines, lowering SLA violation rates to 19.20% and improving overall QoS. The trained models are deployed via a FastAPI backend, enabling real-time, sub-10ms network state inference. Finally, an interactive glassmorphic dashboard built with HTML, CSS, and Chart.js allows for real-time visualization and performance monitoring of the dynamic network slice controller.

# Keywords

5G Network Slicing, Reinforcement Learning, Deep Q-Network, Resource Allocation, Quality of Service, eMBB/URLLC/mMTC

# Section 1: Introduction

## Background
Traditional telecommunication networks allocate bandwidth using static heuristics, leading to rigid architectures. In modern 5G networks, **Network Slicing** allows a single physical network to be divided into multiple virtual networks (slices) running on shared infrastructure. We simulate three primary slice types:
1. **eMBB (Enhanced Mobile Broadband):** High bandwidth for smartphone and AR/VR traffic.
2. **URLLC (Ultra-Reliable Low Latency Communications):** Mission-critical infrastructure, healthcare, and autonomous driving.
3. **mMTC (Massive Machine Type Communications):** Smart cities and massive IoT sensor networks.

## Motivation
Static allocation models fail to adapt effectively during unexpected traffic surges, causing network bottlenecks. To combat this, dynamic allocation is necessary to autonomously shift bandwidth percentages in real-time according to sudden spikes in demand. This dynamic approach minimizes Service Level Agreement (SLA) violations and reduces overall latency, especially for critical URLLC networks.

## Objectives
The primary objectives of this project are:
- Build RL models (Q-Learning and DQN) capable of learning optimal bandwidth allocation policies.
- Maximize network throughput while strictly minimizing latency and ensuring SLA compliance across all 5G slices.
- Deploy an end-to-end real-time dashboard for live prediction and network state simulation.

# Section 2: Proposed Methodology

## System Architecture

The pipeline consists of offline training components and an online interactive dashboard component.

```mermaid
graph TD
    A[(DeepSlice CSV Dataset)] -->|Preprocessing| B(Data Loader)
    B --> C{Custom Gymnasium Environment}
    
    subgraph Reinforcement Learning Agents
    C <-->|State matrix & Rewards| D[Tabular Q-Learning]
    C <-->|State matrix & Rewards| E[Deep Q-Network SB3]
    end
    
    D -->|Export| F[(pkl model)]
    E -->|Export| G[(zip model)]
    
    F --> H[FastAPI Inference Backend]
    G --> H
    
    H <-->|JSON Prediction Payloads| I[Interactive Web Dashboard]
```

## Workflow
1. **Data Preprocessing:** The DeepSlice dataset (63K records) is cleaned, encoded, normalized, and feature-engineered.
2. **Environment Interaction:** At each step, a 15-dimensional state matrix (containing Traffic Load, Latency, Bandwidth Utilization, Packet Loss Rate, and Time-of-day chronological functions) is presented to the RL agent.
3. **Action Selection:** The agent outputs a discrete action between 0 and 9. Each corresponds to a static slice percentage split (e.g., 50% eMBB / 30% URLLC / 20% mMTC).
4. **Reward Calculation:** The environment computes a reward based on a mathematical formula to penalize latency and SLA violations heavily.
5. **Inference & Visualization:** The best-performing model is loaded into a FastAPI backend to serve as an inference router for the interactive Dashboard UI.

# Section 3: Implementation

## Hardware/Software Setup and Tools Used
- **Language:** Python 3.10+
- **RL Algorithms:** Q-Learning (Tabular), Deep Q-Network (using PyTorch and Stable-Baselines3).
- **Environment:** Custom OpenAI Gymnasium (`NetworkSliceEnv`).
- **Data Stack:** DeepSlice dataset, Pandas, NumPy.
- **Backend API:** FastAPI, Uvicorn (HTTP REST API).
- **Frontend UI:** HTML, Vanilla CSS (Glassmorphism), JavaScript, Chart.js for reactive visualizations.
- **Containerization:** Docker for easy deployment and containerized environments.

## Configurations and Development Details
- **Neural Network Architecture (DQN):** Utilizes a Multi-Layer Perceptron consisting of layers `[256, 128, 64]`.
- **Mathematical Reward Function:** 
  The models are optimized mathematically through this equation:
  `R = (α × QoS_Score) - (β × Latency_Penalty) - (γ × SLA_Violations)`
  Where `α=1.0`, `β=0.5`, and `γ=2.0`. The agent is heavily penalized (`-2.0` multiplier) strictly if packet loss exceeds minimum allowances, prioritizing the URLLC slice.

# Section 4: Results and Analysis

## Observations and Performance Metrics

After running 50 rigorous evaluation episodes spanning 25,000 steps of dynamic environment variations, the DQN outperformed standard metrics significantly.

| Metric | DQN Agent | Q-Learning (Tabular) | Random Policy (Baseline) |
| :--- | :--- | :--- | :--- |
| **SLA Violation Rate** | **19.20%** | 22.79% | 43.26% |
| **Avg Violations / episode** | **288** | 341 | 649 |
| **Average Reward** | **-57.25** | -189.27 | -805.69 |
| **RMSE (Error)** | **1.59** | 2.08 | 2.85 |

## Discussion of Results
The DQN successfully learned a highly robust policy that minimized SLA violations to 19.20% under chaotic testing environments, effectively halving the failure rate of a pre-allocated randomized benchmark (43.26%). It successfully digested the continuous arrays and extrapolated effectively to unseen environment states. It secured a massive boost in Average Reward (-57.25) by correctly favoring URLLC priority weighting over other slices during extreme load spikes. Tabular Q-Learning was fast to train but struggled to handle continuous floating-point numbers naturally.

# Conclusion

We have successfully trained, evaluated, and deployed a Reinforcement Learning orchestrator that autonomously manages bandwidth among 5G network slices (eMBB, URLLC, mMTC) in real-time. The Deep Q-Network implementation effectively halved SLA violations compared to a static baseline policy by intelligently responding to sudden traffic spikes. Together with the FastAPI backend and interactive browser interface, the system provides an end-to-end foundation for modern, robust, and autonomous telecommunication resource allocation.

# Future Work

- **Continuous Action Spaces:** Upgrade the action space from a discrete multi-class selection to a continuous distribution (using algorithms like Proximal Policy Optimization (PPO) or Soft Actor-Critic (SAC)) for infinite fine-tuning granularity.
- **Expanded State Scope:** Incorporate geographical traffic anomalies and user-mobility traces to make predictions fully spatially aware.
- **Extended Slicing:** Test the system on larger simulated networks handling more specialized slices, such as dedicated V2X (Vehicle-to-Everything) layers.
