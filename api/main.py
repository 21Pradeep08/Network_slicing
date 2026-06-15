"""
FastAPI Backend
=================
REST API for serving trained RL model predictions,
training metrics, and bandwidth allocation data.

Endpoints:
  GET  /api/health       — Health check
  GET  /api/metrics      — Training metrics
  GET  /api/allocation   — Current bandwidth allocation
  POST /api/predict      — Predict optimal action for a given state
  GET  /api/comparison   — Q-Learning vs DQN comparison
  GET  /api/slices       — Per-slice SLA and QoS info
"""

import os
import sys
import json
import numpy as np
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_loader import DeepSliceDataLoader
from env.network_slice_env import NetworkSliceEnv
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent

# ── App Setup ────────────────────────────────────────────────
app = FastAPI(
    title="5G Network Slicing RL API",
    description="Intelligent dynamic resource allocation for 5G network slices using RL",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global State ─────────────────────────────────────────────
_state = {
    "config": None,
    "ql_agent": None,
    "dqn_agent": None,
    "data_loader": None,
    "env": None,
    "ql_results": None,
    "dqn_results": None,
    "comparison": None,
}


# ── Request/Response Models ──────────────────────────────────
class PredictRequest(BaseModel):
    """Request body for prediction endpoint."""
    traffic_load_embb: float = 0.5
    traffic_load_urllc: float = 0.5
    traffic_load_mmtc: float = 0.3
    latency_embb: float = 0.33
    latency_urllc: float = 0.03
    latency_mmtc: float = 1.0
    bw_util_embb: float = 0.5
    bw_util_urllc: float = 0.4
    bw_util_mmtc: float = 0.3
    packet_loss_embb: float = 1.0
    packet_loss_urllc: float = 0.0001
    packet_loss_mmtc: float = 1.0
    hour_sin: float = 0.0
    hour_cos: float = 1.0
    day_sin: float = 0.0
    agent: str = "dqn"  # "ql" or "dqn"


class PredictResponse(BaseModel):
    """Response for prediction endpoint."""
    action: int
    allocation: Dict[str, float]
    allocation_profile: Dict[str, int]
    agent_used: str


class SliceInfo(BaseModel):
    """Information about a network slice."""
    name: str
    max_delay_ms: float
    max_packet_loss: float
    min_bandwidth_pct: float
    priority_weight: float


# ── Startup ──────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    """Load config, models, and results on startup."""
    import yaml

    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs", "config.yaml"
    )

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            _state["config"] = yaml.safe_load(f)
        print(f"[API] Loaded config from {config_path}")
    else:
        print(f"[API] Warning: Config not found at {config_path}")
        return

    config = _state["config"]

    # Load results
    results_dir = config.get("output", {}).get("results_dir", "outputs/results")

    ql_path = os.path.join(results_dir, "q_learning_results.json")
    if os.path.exists(ql_path):
        with open(ql_path, "r") as f:
            _state["ql_results"] = json.load(f)
        print("[API] Loaded Q-Learning results")

    dqn_path = os.path.join(results_dir, "dqn_results.json")
    if os.path.exists(dqn_path):
        with open(dqn_path, "r") as f:
            _state["dqn_results"] = json.load(f)
        print("[API] Loaded DQN results")

    comp_path = os.path.join(results_dir, "comparison_results.json")
    if os.path.exists(comp_path):
        with open(comp_path, "r") as f:
            _state["comparison"] = json.load(f)
        print("[API] Loaded comparison results")

    # Load agents
    models_dir = config.get("output", {}).get("models_dir", "outputs/models")

    ql_model_path = os.path.join(models_dir, "q_learning_agent.pkl")
    if os.path.exists(ql_model_path):
        ql = QLearningAgent(config)
        ql.load(ql_model_path)
        _state["ql_agent"] = ql

    dqn_model_path = os.path.join(models_dir, "dqn_agent.zip")
    if os.path.exists(dqn_model_path):
        # Need env for DQN
        loader = DeepSliceDataLoader(config["data"]["csv_path"])
        loader.preprocess()
        env = NetworkSliceEnv(data_loader=loader, config=config)
        dqn = DQNAgent(env=env, config=config)
        dqn.load(os.path.join(models_dir, "dqn_agent"))
        _state["dqn_agent"] = dqn
        _state["env"] = env


# ── Endpoints ────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": {
            "q_learning": _state["ql_agent"] is not None,
            "dqn": _state["dqn_agent"] is not None,
        },
        "results_available": {
            "q_learning": _state["ql_results"] is not None,
            "dqn": _state["dqn_results"] is not None,
            "comparison": _state["comparison"] is not None,
        },
    }


@app.get("/api/metrics")
async def get_metrics():
    """Return training metrics for both agents."""
    metrics = {}

    if _state["ql_results"]:
        ql = _state["ql_results"]
        metrics["q_learning"] = {
            "episodes": ql.get("episodes", 0),
            "best_reward": ql.get("best_reward", 0),
            "avg_reward_last_100": ql.get("avg_reward_last_100", 0),
            "avg_sla_violations_last_100": ql.get("avg_sla_violations_last_100", 0),
            "q_table_size": ql.get("q_table_size", 0),
            "training_time": ql.get("training_time_seconds", 0),
            "reward_history": ql.get("training_history", {}).get("rewards", []),
        }

    if _state["dqn_results"]:
        dqn = _state["dqn_results"]
        metrics["dqn"] = {
            "total_timesteps": dqn.get("total_timesteps", 0),
            "num_episodes": dqn.get("num_episodes_trained", 0),
            "avg_reward_last_50": dqn.get("avg_reward_last_50", 0),
            "eval_avg_reward": dqn.get("eval_results", {}).get("avg_reward", 0),
            "training_time": dqn.get("training_time_seconds", 0),
            "reward_history": dqn.get("training_history", {}).get("rewards", []),
        }

    if not metrics:
        raise HTTPException(status_code=404, detail="No training results found")

    return metrics


@app.get("/api/allocation")
async def get_allocation():
    """Return the action profiles (bandwidth allocation options)."""
    profiles = []
    for i, (embb, urllc, mmtc) in enumerate(NetworkSliceEnv.ACTION_PROFILES):
        profiles.append({
            "action_id": i,
            "eMBB_pct": embb,
            "URLLC_pct": urllc,
            "mMTC_pct": mmtc,
        })
    return {"allocation_profiles": profiles, "total_actions": len(profiles)}


@app.post("/api/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Predict optimal bandwidth allocation for a given network state."""
    obs = np.array([
        request.traffic_load_embb,
        request.traffic_load_urllc,
        request.traffic_load_mmtc,
        request.latency_embb,
        request.latency_urllc,
        request.latency_mmtc,
        request.bw_util_embb,
        request.bw_util_urllc,
        request.bw_util_mmtc,
        request.packet_loss_embb,
        request.packet_loss_urllc,
        request.packet_loss_mmtc,
        request.hour_sin,
        request.hour_cos,
        request.day_sin,
    ], dtype=np.float32)

    if request.agent == "ql" and _state["ql_agent"]:
        action = _state["ql_agent"].choose_action_greedy(obs)
        agent_used = "Q-Learning"
    elif request.agent == "dqn" and _state["dqn_agent"]:
        action = _state["dqn_agent"].predict(obs, deterministic=True)
        agent_used = "DQN"
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Agent '{request.agent}' not available. Loaded: "
                   f"ql={_state['ql_agent'] is not None}, "
                   f"dqn={_state['dqn_agent'] is not None}"
        )

    profile = NetworkSliceEnv.ACTION_PROFILES[action]
    return PredictResponse(
        action=action,
        allocation={
            "eMBB": profile[0] / 100.0,
            "URLLC": profile[1] / 100.0,
            "mMTC": profile[2] / 100.0,
        },
        allocation_profile={
            "eMBB_pct": profile[0],
            "URLLC_pct": profile[1],
            "mMTC_pct": profile[2],
        },
        agent_used=agent_used,
    )


@app.get("/api/comparison")
async def get_comparison():
    """Return Q-Learning vs DQN comparison data."""
    if _state["comparison"]:
        return _state["comparison"]
    raise HTTPException(status_code=404, detail="Comparison results not found. Run evaluation first.")


@app.get("/api/slices", response_model=List[SliceInfo])
async def get_slices():
    """Return SLA targets for each slice type."""
    if not _state["config"]:
        raise HTTPException(status_code=500, detail="Config not loaded")

    sla = _state["config"].get("sla", {})
    slices = []
    for name in ["eMBB", "URLLC", "mMTC"]:
        s = sla.get(name, {})
        slices.append(SliceInfo(
            name=name,
            max_delay_ms=s.get("max_delay_ms", 0),
            max_packet_loss=s.get("max_packet_loss", 0),
            min_bandwidth_pct=s.get("min_bandwidth_pct", 0),
            priority_weight=s.get("priority_weight", 1.0),
        ))
    return slices

# ── Frontend Serving ─────────────────────────────────────────
frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

    @app.get("/", include_in_schema=False)
    async def root():
        return FileResponse(os.path.join(frontend_path, "index.html"))


# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
