"""
qkd_env.py
----------
QKD Network Simulation Environment (Gymnasium-compatible)
Implements BB84 with decoy states, GLLP/Shor-Preskill SKR model,
mean-reverting QBER dynamics, key buffer management, and demand injection.

This is the same physics-grounded environment from the paper,
now used to benchmark Classical PPO vs Quantum-Enhanced PPO.

Paper: "Hybrid Quantum-Classical Reinforcement Learning for
        Adaptive QKD Routing in Dynamic Quantum Networks"
Authors: Ibrahim Tare Bashiru, Ebenezer Takyi, Peter Nimbe
         University of Energy and Natural Resources, Ghana
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict


# ─────────────────────────────────────────────────────────────────────────────
# Physical constants (BB84 / decoy-state model)
# ─────────────────────────────────────────────────────────────────────────────
ALPHA_FIBER     = 0.2       # fibre attenuation coefficient [dB/km]
DETECTOR_EFF    = 0.10      # detector efficiency
DARK_COUNT_RATE = 1e-6      # dark count probability per pulse
QBER_THRESHOLD  = 0.11      # BB84 security abort threshold
EC_EFFICIENCY   = 1.16      # error-correction efficiency factor f
PULSE_RATE      = 1e9       # pulses per second


def binary_entropy(x: float) -> float:
    """Binary Shannon entropy h(x) = -x log2(x) - (1-x) log2(1-x)."""
    x = np.clip(x, 1e-10, 1 - 1e-10)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def compute_skr(distance_km: float, qber: float) -> float:
    """
    Compute Secret Key Rate per pulse using GLLP / Shor-Preskill formula
    with decoy-state analysis.

    SKR = Q1 * [1 - h(e1)] - f * Q_mu * h(E_mu)

    Returns 0 if QBER >= 0.11 (security threshold).
    """
    if qber >= QBER_THRESHOLD:
        return 0.0

    # Link transmittance
    eta_link  = 10 ** (-ALPHA_FIBER * distance_km / 10)
    eta_total = eta_link * DETECTOR_EFF

    # Overall gain (detection probability per pulse)
    Q_mu = 1 - np.exp(-eta_total) + DARK_COUNT_RATE

    # Single-photon gain (decoy-state lower bound)
    Q1 = eta_total * np.exp(-eta_total)

    # Single-photon QBER upper bound (decoy estimate)
    e1 = (DARK_COUNT_RATE + qber * Q_mu) / max(Q1, 1e-12)
    e1 = min(e1, 0.5)

    # GLLP secret key rate
    raw = Q1 * (1 - binary_entropy(e1)) - EC_EFFICIENCY * Q_mu * binary_entropy(qber)
    return float(max(raw, 0.0)) * PULSE_RATE  # convert to bits/second


# ─────────────────────────────────────────────────────────────────────────────
# Network topology helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_topology(n_nodes: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a random connected quantum network topology.

    Returns:
        adj:  (N, N) boolean adjacency matrix
        dist: (N, N) link distances in km
    """
    rng  = np.random.default_rng(seed)
    adj  = np.zeros((n_nodes, n_nodes), dtype=bool)
    dist = np.zeros((n_nodes, n_nodes))

    # Spanning tree guarantees connectivity
    for i in range(1, n_nodes):
        j = rng.integers(0, i)
        adj[i, j] = adj[j, i] = True
        d = rng.uniform(10, 100)
        dist[i, j] = dist[j, i] = d

    # Additional random edges (~35% density)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if not adj[i, j] and rng.random() < 0.35:
                adj[i, j] = adj[j, i] = True
                d = rng.uniform(10, 100)
                dist[i, j] = dist[j, i] = d

    return adj, dist


def k_shortest_paths(adj: np.ndarray, src: int, dst: int, k: int = 5):
    """Yen's k-shortest simple paths using BFS/Dijkstra."""
    from heapq import heappush, heappop

    n    = adj.shape[0]
    best = []
    cands = []
    count = [0] * n

    heappush(cands, (0, [src]))

    while cands and len(best) < k:
        cost, path = heappop(cands)
        node = path[-1]
        count[node] += 1

        if count[node] > k:
            continue
        if node == dst:
            best.append(path)
            continue

        for nxt in range(n):
            if adj[node, nxt] and nxt not in path:
                heappush(cands, (cost + 1, path + [nxt]))

    # Pad to exactly k routes
    if not best:
        best = [[src, dst]] if adj[src, dst] else [[src]]
    while len(best) < k:
        best.append(best[0])

    return best[:k]


# ─────────────────────────────────────────────────────────────────────────────
# QKD Network Gymnasium Environment
# ─────────────────────────────────────────────────────────────────────────────

class QKDNetworkEnv(gym.Env):
    """
    Gymnasium environment for multi-node QKD optical network routing.

    Observation space (flattened, normalised to [0,1]):
        - QBER per link:        (N, N) / 0.25
        - SKR per link:         (N, N) / SKR_max
        - Buffer level per node: (N,)  / B_max
        - Demand matrix:        (N, N)

    Action space:
        Discrete K=5 — index into pre-computed candidate routes for
        the highest-demand source-destination pair.

    Reward:
        R_t = λ1·r_SKR − λ2·r_QBER − λ3·r_hop
        Security-aware: QBER penalty activates above 5%,
        providing 6-point early-warning margin below the 11% abort threshold.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_nodes:      int   = 8,
        k_routes:     int   = 5,
        buf_capacity: float = 1e6,    # bits
        episode_len:  int   = 100,
        seed:         int   = 0,
        lambdas:      tuple = (1.0, 5.0, 0.3),  # (SKR, QBER, hop)
    ):
        super().__init__()
        self.n_nodes     = n_nodes
        self.k_routes    = k_routes
        self.buf_cap     = buf_capacity
        self.episode_len = episode_len
        self.lam         = lambdas
        self._seed       = seed
        self.rng         = np.random.default_rng(seed)

        # Build static topology
        self.adj, self.dist = build_topology(n_nodes, seed)

        # Observation: QBER(N²) + SKR_norm(N²) + buf(N) + demand(N²)
        obs_dim = n_nodes * n_nodes + n_nodes * n_nodes + n_nodes + n_nodes * n_nodes
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(k_routes)
        self.obs_dim      = obs_dim

        # Internal state
        self.qber    = np.zeros((n_nodes, n_nodes))
        self.skr     = np.zeros((n_nodes, n_nodes))
        self.buffers = np.zeros(n_nodes)
        self.demand  = np.zeros((n_nodes, n_nodes))
        self._step   = 0
        self._src    = 0
        self._dst    = 1

        # Pre-compute all-pair k-shortest routes (static topology)
        self._all_routes: Dict = {}
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j:
                    self._all_routes[(i, j)] = k_shortest_paths(
                        self.adj, i, j, k_routes
                    )

        self._cur_routes = self._all_routes.get((0, 1), [[0, 1]] * k_routes)

    # ── Channel dynamics ───────────────────────────────────────────────────

    def _update_channels(self):
        """Simulate QBER mean-reverting random walk (Eq. 7 in paper)."""
        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                if self.adj[i, j]:
                    base  = 0.03 + 0.05 * (self.dist[i, j] / 100)
                    noise = self.rng.normal(0, 0.005)
                    self.qber[i, j]  = np.clip(self.qber[i, j] + noise, 0.001, 0.25)
                    self.qber[i, j] += 0.05 * (base - self.qber[i, j])
                    self.qber[j, i]  = self.qber[i, j]
                    s = compute_skr(self.dist[i, j], self.qber[i, j])
                    self.skr[i, j] = self.skr[j, i] = s

    def _inject_demand(self):
        """Inject new demand; decay existing demand by 10%."""
        self.demand *= 0.9
        n_new = self.rng.integers(1, 4)
        for _ in range(n_new):
            i = self.rng.integers(0, self.n_nodes)
            j = self.rng.integers(0, self.n_nodes)
            if i != j:
                self.demand[i, j] += self.rng.uniform(0.1, 0.5)
        self.demand = np.clip(self.demand, 0, 1)

    def _new_demand_pair(self):
        """Select the highest-demand (src, dst) pair to route."""
        idx = np.unravel_index(np.argmax(self.demand), self.demand.shape)
        self._src, self._dst = int(idx[0]), int(idx[1])
        if self._src == self._dst:
            self._src, self._dst = 0, 1
        self._cur_routes = self._all_routes.get(
            (self._src, self._dst),
            [[self._src, self._dst]] * self.k_routes
        )

    # ── Gymnasium interface ────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                if self.adj[i, j]:
                    base = 0.03 + 0.05 * (self.dist[i, j] / 100)
                    self.qber[i, j] = self.qber[j, i] = base
                    s = compute_skr(self.dist[i, j], base)
                    self.skr[i, j] = self.skr[j, i] = s

        self.buffers = self.rng.uniform(0.3, 0.7, self.n_nodes) * self.buf_cap
        self.demand  = np.zeros((self.n_nodes, self.n_nodes))
        self._inject_demand()
        self._step = 0
        self._new_demand_pair()
        return self._get_obs(), {}

    def step(self, action: int):
        action = int(action) % len(self._cur_routes)
        route  = self._cur_routes[action]
        hops   = len(route) - 1

        # Compute path-level QBER and SKR
        path_qber = 0.0
        path_skr  = float("inf")
        for k in range(hops):
            u, v = route[k], route[k + 1]
            path_qber = max(path_qber, self.qber[u, v])
            if self.skr[u, v] > 0:
                path_skr = min(path_skr, self.skr[u, v])
            else:
                path_skr = 0.0
        if path_skr == float("inf"):
            path_skr = 0.0

        # Reward components (Eq. 9 in paper)
        skr_norm  = min(path_skr / 1e6, 1.0)
        qber_pen  = max(0.0, path_qber - 0.05) * 10
        hop_cost  = hops / self.n_nodes

        reward = (
            self.lam[0] * skr_norm
          - self.lam[1] * qber_pen
          - self.lam[2] * hop_cost
        )

        # Update buffers
        if path_skr > 0 and path_qber < QBER_THRESHOLD:
            for node in route[1:-1]:
                self.buffers[node] = max(
                    0, self.buffers[node] - path_skr * 0.0001
                )
            self.buffers[self._dst] = min(
                self.buf_cap,
                self.buffers[self._dst] + path_skr * 0.001
            )

        # Environment transition
        self._update_channels()
        self._inject_demand()
        self.demand[self._src, self._dst] = max(
            0, self.demand[self._src, self._dst] - 0.3
        )
        self._new_demand_pair()
        self._step += 1

        terminated = False
        truncated  = self._step >= self.episode_len

        info = {
            "path":         route,
            "path_qber":    round(path_qber, 4),
            "path_skr_bps": round(path_skr, 2),
            "hops":         hops,
            "skr_norm":     round(skr_norm, 4),
            "violation":    1 if path_qber >= QBER_THRESHOLD else 0,
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        max_skr = max(self.skr.max(), 1.0)
        return np.concatenate([
            self.qber.flatten() / 0.25,
            self.skr.flatten()  / max_skr,
            self.buffers        / self.buf_cap,
            self.demand.flatten(),
        ]).astype(np.float32)

    def render(self):
        print(f"Step {self._step} | {self._src}→{self._dst} | "
              f"QBER_mean={self.qber[self.adj].mean():.4f}")
