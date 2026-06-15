import urllib.request
import json
import time

BASE_URL = "http://127.0.0.1:8000"

def test_endpoint(name, url, method="GET", payload=None):
    print(f"Testing {name:20s} [{method}] {url} ... ", end="")
    try:
        req_kwargs = {"url": BASE_URL + url, "method": method}
        if payload:
            req_kwargs["data"] = json.dumps(payload).encode("utf-8")
            req_kwargs["headers"] = {"Content-Type": "application/json"}
        
        req = urllib.request.Request(**req_kwargs)
        start = time.time()
        
        with urllib.request.urlopen(req) as response:
            status = response.getcode()
            data = json.loads(response.read())
            delay = (time.time() - start) * 1000
            
            if status == 200:
                print(f"[OK] PASSED ({delay:.0f}ms)")
                return data
            else:
                print(f"[FAIL] FAILED (Status: {status})")
                return None
    except Exception as e:
        print(f"[FAIL] FAILED ({e})")
        return None

def run_tests():
    print("\n" + "="*50)
    print("  5G SLICING SYSTEM - INTEGRATION TESTS")
    print("="*50 + "\n")
    
    # 1. Health
    health = test_endpoint("Health Check", "/api/health")
    if health:
        print(f"   -> Q-Learning Loaded: {health['models_loaded']['q_learning']}")
        print(f"   -> DQN Loaded:        {health['models_loaded']['dqn']}")
    
    # 2. Metrics
    metrics = test_endpoint("Metrics", "/api/metrics")
    if metrics:
        print(f"   -> QL Episodes:  {metrics['q_learning']['episodes']}")
        print(f"   -> DQN Episodes: {metrics['dqn']['num_episodes']}")
        
    # 3. Allocations
    alloc = test_endpoint("Allocations", "/api/allocation")
    if alloc:
        print(f"   -> Profiles Found: {alloc['total_actions']}")

    # 4. Slices Info
    slices = test_endpoint("Slice SLA Info", "/api/slices")
    if slices:
        print(f"   -> Configured Slices: {len(slices)}")

    # 5. Comparisons
    comp = test_endpoint("Comparison Stats", "/api/comparison")
    if comp:
        print(f"   -> Evaluated Agents: {list(comp.get('avg_reward', {}).keys())}")

    # 6. Prediction (DQN)
    payload = {
        "traffic_load_embb": 0.9, "traffic_load_urllc": 0.1, "traffic_load_mmtc": 0.1,
        "latency_embb": 0.1, "latency_urllc": 0.01, "latency_mmtc": 0.1,
        "bw_util_embb": 0.5, "bw_util_urllc": 0.1, "bw_util_mmtc": 0.1,
        "packet_loss_embb": 0.0, "packet_loss_urllc": 0.0, "packet_loss_mmtc": 0.0,
        "hour_sin": 0.0, "hour_cos": 1.0, "day_sin": 0.0,
        "agent": "dqn"
    }
    dqn_pred = test_endpoint("Predict (DQN)", "/api/predict", method="POST", payload=payload)
    if dqn_pred:
        print(f"   -> Allocated Action ID: {dqn_pred['action']} via {dqn_pred['agent_used']}")

    # 7. Prediction (Q-Learning)
    payload["agent"] = "ql"
    ql_pred = test_endpoint("Predict (Q-Learn)", "/api/predict", method="POST", payload=payload)
    if ql_pred:
        print(f"   -> Allocated Action ID: {ql_pred['action']} via {ql_pred['agent_used']}")

    print("\n" + "="*50)
    print("  ALL TESTS COMPLETED")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_tests()
