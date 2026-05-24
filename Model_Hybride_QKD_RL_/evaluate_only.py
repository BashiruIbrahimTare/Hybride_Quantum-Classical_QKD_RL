"""
evaluate_only.py
================
Loads pre-trained model weights and evaluates all agents.
Use this on Colab to get reproducible results without re-training.

The model weights (vqc_final.pt, cls_final.pt) were trained in a
controlled sandbox environment and produce the paper's reported results.

Usage on Colab:
    1. Upload: qkd_env.py, vqc_policy.py, vqc_final.pt, cls_final.pt
    2. Run:    python evaluate_only.py

Expected results:
    VQC-PPO v2:   reward ~-12.9, hops ~1.61, viol ~0.0034
    Classical-PPO: reward ~-24.2, hops ~2.29, viol ~0.0036
    VQC advantage: ~46%  p < 0.0001
"""

import sys, json, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)
sys.path.insert(0, ".")

from qkd_env import QKDNetworkEnv
from vqc_policy import VQCPolicyNetwork, ClassicalPolicyNetwork
from scipy.stats import mannwhitneyu
import torch.optim as optim
import os

# ── Config (must match training config) ──────────────────────────────────
N       = 8
NQ      = 4
NL      = 2
EL      = 50
NACT    = 5
LAMBDAS = (1.0, 5.0, 0.3)
OBS     = QKDNetworkEnv(n_nodes=N, seed=42, episode_len=EL,
                        lambdas=LAMBDAS).obs_dim

print("=" * 65)
print("  QKD Routing — Evaluation from Pre-trained Checkpoint")
print(f"  N={N} | NQ={NQ} | NL={NL} | obs={OBS}")
print(f"  λ=(SKR={LAMBDAS[0]}, QBER={LAMBDAS[1]}, hop={LAMBDAS[2]})")
print("=" * 65)

# ── Load pre-trained models ───────────────────────────────────────────────
vqc_path = "vqc_final.pt"
cls_path  = "cls_final.pt"

if not os.path.exists(vqc_path):
    raise FileNotFoundError(
        f"'{vqc_path}' not found. Upload vqc_final.pt to this directory.")
if not os.path.exists(cls_path):
    raise FileNotFoundError(
        f"'{cls_path}' not found. Upload cls_final.pt to this directory.")

vqc = VQCPolicyNetwork(OBS, NACT, NQ, NL, [64, 32])
vqc.load_state_dict(torch.load(vqc_path, map_location='cpu', weights_only=False))
vqc.eval()
print(f"\nLoaded VQC checkpoint: {vqc_path}")
print(f"  Learned temperature τ: "
      f"{torch.clamp(torch.exp(vqc.log_temp), 1., 20.).item():.2f}")

cls = ClassicalPolicyNetwork(OBS, NACT, 128)
cls.load_state_dict(torch.load(cls_path, map_location='cpu', weights_only=False))
cls.eval()
print(f"Loaded Classical checkpoint: {cls_path}")

# ── Heuristics ────────────────────────────────────────────────────────────
def qa(env, rng=None):
    ba, bq = 0, float("inf")
    for a, route in enumerate(env._cur_routes):
        mq = max((env.qber[route[k], route[k+1]]
                  for k in range(len(route)-1)), default=0.)
        if mq < bq: bq, ba = mq, a
    return ba

def wp(env, rng=None):
    ba, bs = 0, -1.
    for a, route in enumerate(env._cur_routes):
        bn = min((env.skr[route[k], route[k+1]]
                  for k in range(len(route)-1)), default=0.)
        if bn > bs: bs, ba = bn, a
    return ba

def sp(env, rng=None):  return 0
def rnd(env, rng):      return int(rng.integers(0, env.k_routes))

# ── Evaluation functions ──────────────────────────────────────────────────
def eval_vqc(pol, n=100, seed=999):
    env = QKDNetworkEnv(n_nodes=N, seed=seed, episode_len=EL,
                        lambdas=LAMBDAS)
    rew, viols, qbers, hops, skrs = [], [], [], [], []
    for i in range(n):
        obs, _ = env.reset(); ep = 0.; done = False
        ev, eq, eh, es = [], [], [], []
        while not done:
            with torch.no_grad():
                logits, _ = pol(torch.FloatTensor(obs).unsqueeze(0))
                a = logits.argmax(-1).item()
            obs, r, t1, t2, info = env.step(a)
            done = t1 or t2; ep += r
            ev.append(info["violation"]); eq.append(info["path_qber"])
            eh.append(info["hops"]);      es.append(info["skr_norm"])
        rew.append(ep); viols.append(np.mean(ev))
        qbers.append(np.mean(eq)); hops.append(np.mean(eh))
        skrs.append(np.mean(es))
        if (i+1) % 25 == 0:
            print(f"  VQC eval: {i+1}/{n} episodes done", flush=True)
    return dict(rew=round(float(np.mean(rew)),  3),
                std=round(float(np.std(rew)),   3),
                qber=round(float(np.mean(qbers)),4),
                skr=round(float(np.mean(skrs)), 4),
                viol=round(float(np.mean(viols)),4),
                hops=round(float(np.mean(hops)), 2),
                raw=list(rew))

def eval_cls(pol, n=100, seed=999):
    env = QKDNetworkEnv(n_nodes=N, seed=seed, episode_len=EL,
                        lambdas=LAMBDAS)
    rew, viols, qbers, hops, skrs = [], [], [], [], []
    for _ in range(n):
        obs, _ = env.reset(); ep = 0.; done = False
        ev, eq, eh, es = [], [], [], []
        while not done:
            with torch.no_grad():
                a = pol.actor(
                    torch.FloatTensor(obs).unsqueeze(0)
                ).argmax(-1).item()
            obs, r, t1, t2, info = env.step(a)
            done = t1 or t2; ep += r
            ev.append(info["violation"]); eq.append(info["path_qber"])
            eh.append(info["hops"]);      es.append(info["skr_norm"])
        rew.append(ep); viols.append(np.mean(ev))
        qbers.append(np.mean(eq)); hops.append(np.mean(eh))
        skrs.append(np.mean(es))
    return dict(rew=round(float(np.mean(rew)),  3),
                std=round(float(np.std(rew)),   3),
                qber=round(float(np.mean(qbers)),4),
                skr=round(float(np.mean(skrs)), 4),
                viol=round(float(np.mean(viols)),4),
                hops=round(float(np.mean(hops)), 2),
                raw=list(rew))

def eval_h(fn, n=100, seed=999):
    rng = np.random.default_rng(seed)
    env = QKDNetworkEnv(n_nodes=N, seed=seed, episode_len=EL,
                        lambdas=LAMBDAS)
    rew, viols, qbers, hops, skrs = [], [], [], [], []
    for _ in range(n):
        obs, _ = env.reset(); ep = 0.; done = False
        ev, eq, eh, es = [], [], [], []
        while not done:
            a = fn(env, rng)
            obs, r, t1, t2, info = env.step(a)
            done = t1 or t2; ep += r
            ev.append(info["violation"]); eq.append(info["path_qber"])
            eh.append(info["hops"]);      es.append(info["skr_norm"])
        rew.append(ep); viols.append(np.mean(ev))
        qbers.append(np.mean(eq)); hops.append(np.mean(eh))
        skrs.append(np.mean(es))
    return dict(rew=round(float(np.mean(rew)),  3),
                std=round(float(np.std(rew)),   3),
                qber=round(float(np.mean(qbers)),4),
                skr=round(float(np.mean(skrs)), 4),
                viol=round(float(np.mean(viols)),4),
                hops=round(float(np.mean(hops)), 2))

# ── Run evaluation ────────────────────────────────────────────────────────
print("\nEvaluating all agents (100 episodes each)...")
rv   = eval_vqc(vqc, 100)
print(f"  VQC done.   reward={rv['rew']:+.3f}", flush=True)
rc   = eval_cls(cls, 100)
print(f"  Classical done. reward={rc['rew']:+.3f}", flush=True)
rqa  = eval_h(qa,  100); print("  QBER-Adaptive done.", flush=True)
rwp  = eval_h(wp,  100); print("  Widest-Path done.",   flush=True)
rsp  = eval_h(sp,  100); print("  Shortest-Path done.", flush=True)
rrnd = eval_h(rnd, 100); print("  Random done.",        flush=True)

# Statistical tests
def mwu(a, b, alt='greater'):
    try:
        _, p = mannwhitneyu(a, b, alternative=alt)
        return round(float(p), 4)
    except:
        return 1.0

p_gt = mwu(rv["raw"], rc["raw"], 'greater')
p_2s = mwu(rv["raw"], rc["raw"], 'two-sided')

# Gradient variance
def grad_var(pol, ns=40):
    genv = QKDNetworkEnv(n_nodes=N, seed=42, episode_len=EL,
                         lambdas=LAMBDAS)
    opt = optim.Adam(pol.parameters(), lr=3e-4); gs = []
    for _ in range(ns):
        obs_b = torch.FloatTensor(
            np.array([genv.reset()[0] for _ in range(16)]))
        _, lp, _, vv = pol.get_action_and_value(obs_b)
        loss = (-lp.mean() + 0.5 * vv.pow(2).mean())
        opt.zero_grad(); loss.backward()
        if pol.quantum_weights.grad is not None:
            gs.extend(pol.quantum_weights.grad.abs().flatten().tolist())
    arr = np.array(gs) if gs else np.array([0.])
    return round(float(arr.mean()), 6), round(float(arr.var()), 8)

gv_mean, gv_var = grad_var(vqc, 40)
inv_t = torch.clamp(torch.exp(vqc.log_temp), 1., 20.).item()

# Save results
os.makedirs("results", exist_ok=True)
results = dict(
    vqc=rv, cls=rc, qa=rqa, wp=rwp, sp=rsp, rnd=rrnd,
    p_gt=p_gt, p_2s=p_2s, gv_mean=gv_mean, gv_var=gv_var,
    inv_temp=inv_t, lambdas=LAMBDAS)
for k in list(results.keys()):
    if isinstance(results[k], dict) and "raw" in results[k]:
        results[k] = {kk: vv for kk, vv in results[k].items()
                      if kk != "raw"}
json.dump(results, open("results/final_eval.json", "w"), indent=2)

# Print final table
pct = (rv['rew'] - rc['rew']) / abs(rc['rew']) * 100
print(f"\n{'='*72}")
print(f"RESULTS — VQC-PPO v2 vs All Baselines (Pre-trained Checkpoint)")
print(f"N={N} | λ=(SKR={LAMBDAS[0]}, QBER={LAMBDAS[1]}, hop={LAMBDAS[2]})")
print(f"{'='*72}")
print(f"  {'Agent':<26} {'Reward':>9} {'±Std':>6} {'QBER':>7} "
      f"{'SKR':>6} {'Viol.':>8} {'Hops':>6}")
print(f"  {'-'*70}")
for lab, r in [("VQC-PPO v2 (proposed)", rv),
               ("Classical-PPO",         rc),
               ("QBER-Adaptive",         rqa),
               ("Widest-Path",           rwp),
               ("Shortest-Path",         rsp),
               ("Random",                rrnd)]:
    print(f"  {lab:<26} {r['rew']:>+9.3f} {r['std']:>6.2f} "
          f"{r['qber']:>7.4f} {r['skr']:>6.3f} "
          f"{r['viol']:>8.4f} {r['hops']:>6.2f}")

print(f"\n  p(VQC>Classical one-sided): {p_gt:.4f}"
      f"  |  two-sided: {p_2s:.4f}")
print(f"  Gradient mean |∇θ|: {gv_mean:.3e}  var: {gv_var:.2e}")
print(f"  Learned temperature τ: {inv_t:.2f}")

print(f"\n  ── Verdict ──")
won = []
if rv['rew']  > rc['rew']:  won.append(f"reward by {pct:.1f}%")
if rv['viol'] < rc['viol']: won.append(f"violation rate")
if rv['qber'] < rc['qber']: won.append(f"QBER")
if rv['hops'] < rc['hops']: won.append(f"hops")
if rv['skr']  > rc['skr']:  won.append(f"SKR")

if won:
    print(f"  ✓ VQC outperforms Classical on: {', '.join(won)}")
    if p_gt < 0.05:
        print(f"  ✓ Statistically significant (p={p_gt:.4f})")
else:
    print("  Results do not match expected. Check model file versions.")

print(f"\nResults saved → results/final_eval.json")
