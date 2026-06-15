// API Base URL (Relative works when served from FastAPI)
const API_BASE = '/api';

// Theme Colors for charts
const COLORS = {
    embb: '#4FC3F7',
    urllc: '#FF7043',
    mmtc: '#66BB6A',
    dqn: '#29B6F6',
    ql: '#AB47BC',
    random: '#BDBDBD',
    grid: 'rgba(255, 255, 255, 0.1)',
    text: '#9BA3AF'
};

// Chart Instances
let allocationChart = null;
let performanceChart = null;
let convergenceChart = null;

// Initialize Dashboard
document.addEventListener('DOMContentLoaded', () => {
    initSliders();
    initCharts();
    setupEventListeners();
    
    // Fetch initial data
    fetchComparison();
    fetchMetrics();
    
    // Trigger initial prediction
    document.getElementById('predict-btn').click();
});

let predictTimeout = null;

// Sync slider values with text display
function initSliders() {
    const sliders = ['load-embb', 'load-urllc', 'load-mmtc'];
    sliders.forEach(id => {
        const slider = document.getElementById(id);
        const display = document.getElementById(`val-${id.split('-')[1]}`);
        slider.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value).toFixed(2);
            display.textContent = val;
            
            // Auto-predict on slide with debounce
            clearTimeout(predictTimeout);
            predictTimeout = setTimeout(() => {
                handlePredict();
            }, 100);
        });
    });
}

// Setup global event listeners
function setupEventListeners() {
    const predictBtn = document.getElementById('predict-btn');
    predictBtn.addEventListener('click', handlePredict);
    
    const agentSelect = document.getElementById('agent-select');
    agentSelect.addEventListener('change', handlePredict);
}

// Predict Functionality
async function handlePredict() {
    const btn = document.getElementById('predict-btn');
    const originalText = '<i class="fa-solid fa-bolt"></i> Compute Optimal Slice';
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Computing...';
    btn.disabled = true;

    // Force browser reflow to guarantee the 'Computing...' text renders
    void btn.offsetWidth;

    const payload = {
        traffic_load_embb: parseFloat(document.getElementById('load-embb').value),
        traffic_load_urllc: parseFloat(document.getElementById('load-urllc').value),
        traffic_load_mmtc: parseFloat(document.getElementById('load-mmtc').value),
        latency_embb: 0.33,
        latency_urllc: 0.03,
        latency_mmtc: 1.0,
        bw_util_embb: 0.5,
        bw_util_urllc: 0.4,
        bw_util_mmtc: 0.3,
        packet_loss_embb: 1.0,
        packet_loss_urllc: 0.0001,
        packet_loss_mmtc: 1.0,
        hour_sin: 0.0,
        hour_cos: 1.0,
        day_sin: 0.0,
        agent: document.getElementById('agent-select').value
    };

    try {
        // Enforce a minimum 300ms delay for visual feedback
        const fetchPromise = fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const delayPromise = new Promise(r => setTimeout(r, 300));
        
        const [res] = await Promise.all([fetchPromise, delayPromise]);
        const data = await res.json();
        
        // Update Chart
        const alloc = data.allocation_profile;
        updateAllocationChart([alloc.eMBB_pct, alloc.URLLC_pct, alloc.mMTC_pct]);
        
        // Update UI Stats
        document.getElementById('pct-embb').textContent = `${alloc.eMBB_pct}%`;
        document.getElementById('pct-urllc').textContent = `${alloc.URLLC_pct}%`;
        document.getElementById('pct-mmtc').textContent = `${alloc.mMTC_pct}%`;

    } catch (err) {
        console.error('Prediction failed:', err);
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

// Fetch Agent Comparison Data
async function fetchComparison() {
    try {
        const res = await fetch(`${API_BASE}/comparison`);
        const data = await res.json();
        
        const qlSLA = data.sla_violation_rate_pct["Q-Learning"];
        const dqnSLA = data.sla_violation_rate_pct["DQN"];
        const randSLA = data.sla_violation_rate_pct["Random"];

        updatePerformanceChart([qlSLA, dqnSLA, randSLA]);
        
        document.getElementById('best-agent').textContent = data.winners.avg_reward || "DQN";
        
    } catch (err) {
        console.error('Failed to fetch comparison:', err);
    }
}

// Fetch Training Metrics
async function fetchMetrics() {
    try {
        const res = await fetch(`${API_BASE}/metrics`);
        const data = await res.json();
        
        const qlRewards = data.q_learning.reward_history;
        const dqnRewards = data.dqn.reward_history;

        // Smooth data for better visualization
        const smoothedQL = smoothData(qlRewards, 50);
        const smoothedDQN = smoothData(dqnRewards, 50);

        updateConvergenceChart(smoothedQL, smoothedDQN);
        
        const totalEp = (data.q_learning.episodes || 500) + (data.dqn.num_episodes || 200);
        document.getElementById('total-episodes').textContent = totalEp;
        
    } catch (err) {
        console.error('Failed to fetch metrics:', err);
    }
}

// Moving average smoother
function smoothData(data, windowSize) {
    if(!data || data.length === 0) return [];
    let res = [];
    for(let i=0; i<data.length; i++) {
        let start = Math.max(0, i - windowSize);
        let windowSlice = data.slice(start, i+1);
        let avg = windowSlice.reduce((a,b) => a+b, 0) / windowSlice.length;
        res.push(avg);
    }
    return res;
}

// ==========================================
// Chart.js Implementations
// ==========================================

Chart.defaults.color = COLORS.text;
Chart.defaults.font.family = "'Outfit', sans-serif";

function initCharts() {
    // 1. Allocation Pie Chart
    const ctxAlloc = document.getElementById('allocation-chart').getContext('2d');
    allocationChart = new Chart(ctxAlloc, {
        type: 'doughnut',
        data: {
            labels: ['eMBB', 'URLLC', 'mMTC'],
            datasets: [{
                data: [33, 33, 34],
                backgroundColor: [COLORS.embb, COLORS.urllc, COLORS.mmtc],
                borderWidth: 0,
                hoverOffset: 10
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '75%',
            plugins: {
                legend: { display: false }
            }
        }
    });

    // 2. Performance Bar Chart
    const ctxPerf = document.getElementById('performance-chart').getContext('2d');
    performanceChart = new Chart(ctxPerf, {
        type: 'bar',
        data: {
            labels: ['Q-Learning', 'DQN', 'Random'],
            datasets: [{
                label: 'SLA Violation Rate (%)',
                data: [0, 0, 0],
                backgroundColor: [COLORS.ql, COLORS.dqn, COLORS.random],
                borderRadius: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: { color: COLORS.grid }
                },
                x: {
                    grid: { display: false }
                }
            }
        }
    });

    // 3. Convergence Line Chart
    const ctxConv = document.getElementById('convergence-chart').getContext('2d');
    convergenceChart = new Chart(ctxConv, {
        type: 'line',
        data: {
            labels: Array.from({length: 500}, (_, i) => i + 1), // Proxy x-axis
            datasets: [
                {
                    label: 'Q-Learning',
                    data: [],
                    borderColor: COLORS.ql,
                    borderWidth: 2,
                    tension: 0.1,
                    pointRadius: 0
                },
                {
                    label: 'DQN',
                    data: [],
                    borderColor: COLORS.dqn,
                    borderWidth: 2,
                    tension: 0.1,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                y: { grid: { color: COLORS.grid } },
                x: { 
                    grid: { display: false },
                    ticks: { maxTicksLimit: 10 }
                }
            }
        }
    });
}

function updateAllocationChart(dataArr) {
    if(allocationChart) {
        allocationChart.data.datasets[0].data = dataArr;
        allocationChart.update();
    }
}

function updatePerformanceChart(dataArr) {
    if(performanceChart) {
        performanceChart.data.datasets[0].data = dataArr;
        performanceChart.update();
    }
}

function updateConvergenceChart(qlData, dqnData) {
    if(convergenceChart) {
        // Adjust x-axis labels based on max length
        const maxLen = Math.max(qlData.length, dqnData.length);
        convergenceChart.data.labels = Array.from({length: maxLen}, (_, i) => i + 1);
        
        convergenceChart.data.datasets[0].data = qlData;
        convergenceChart.data.datasets[1].data = dqnData;
        convergenceChart.update();
    }
}
