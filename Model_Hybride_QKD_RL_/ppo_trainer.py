"""
ppo_trainer.py
--------------
Proximal Policy Optimisation (PPO) Training Engine.

Supports both:
  - ClassicalPolicyNetwork (MLP baseline from original paper)
  - VQCPolicyNetwork       (quantum-enhanced policy — new contribution)

The same training loop is used for both, ensuring a fair comparison.

PPO Algorithm:
  1. Collect rollouts using current policy
  2. Compute Generalised Advantage Estimates (GAE)
  3. Update policy using clipped PPO objective
  4. Update value function using MSE loss
  5. Repeat

Paper: "Hybrid Quantum-Classical Reinforcement Learning for
        Adaptive QKD Routing in Dynamic Quantum Networks"
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Optional
import time


class PPOTrainer:
    """
    PPO trainer that works with any policy implementing
    get_action_and_value() and get_value().

    Hyperparameters match the original paper exactly,
    enabling direct comparison between Classical and VQC policies.
    """

    def __init__(
        self,
        policy,
        env,
        # PPO hyperparameters (from paper Table 1)
        learning_rate:  float = 3e-4,
        n_steps:        int   = 512,    # rollout length
        batch_size:     int   = 64,
        n_epochs:       int   = 10,
        gamma:          float = 0.99,
        gae_lambda:     float = 0.95,
        clip_range:     float = 0.2,
        ent_coef:       float = 0.01,
        vf_coef:        float = 0.5,
        max_grad_norm:  float = 0.5,
        device:         str   = "cpu",
        policy_name:    str   = "Policy",
    ):
        self.policy       = policy.to(device)
        self.env          = env
        self.lr           = learning_rate
        self.n_steps      = n_steps
        self.batch_size   = batch_size
        self.n_epochs     = n_epochs
        self.gamma        = gamma
        self.gae_lambda   = gae_lambda
        self.clip_range   = clip_range
        self.ent_coef     = ent_coef
        self.vf_coef      = vf_coef
        self.max_grad_norm = max_grad_norm
        self.device       = device
        self.policy_name  = policy_name

        # IMPROVEMENT 4: Dual optimisers — quantum params get lower LR
        # Classical parameters converge well at 3e-4.
        # Quantum rotation angles need a gentler update (1e-3) to avoid
        # overshooting in the curved loss landscape of the Bloch sphere.
        if hasattr(policy, 'quantum_param_group'):
            self.optimizer = optim.Adam([
                policy.quantum_param_group(lr=1e-3),
                policy.classical_param_group(lr=learning_rate),
            ])
        else:
            self.optimizer = optim.Adam(policy.parameters(), lr=learning_rate)

        # Logging
        self.episode_rewards   = []
        self.episode_qbers     = []
        self.episode_skrs      = []
        self.episode_violations= []
        self.episode_hops      = []
        self.timesteps_log     = []
        self.total_timesteps   = 0

    # ── Rollout Collection ─────────────────────────────────────────────────

    def collect_rollout(self):
        """
        Collect n_steps of experience from the environment.

        Returns buffers of:
            obs, actions, log_probs, rewards, dones, values
        """
        obs_buf      = np.zeros((self.n_steps, self.env.obs_dim), dtype=np.float32)
        action_buf   = np.zeros(self.n_steps, dtype=np.int64)
        logprob_buf  = np.zeros(self.n_steps, dtype=np.float32)
        reward_buf   = np.zeros(self.n_steps, dtype=np.float32)
        done_buf     = np.zeros(self.n_steps, dtype=np.float32)
        value_buf    = np.zeros(self.n_steps, dtype=np.float32)

        # Info tracking
        ep_rewards, ep_qbers, ep_violations, ep_hops = [], [], [], []
        ep_reward, ep_q, ep_v, ep_h = 0.0, [], [], []

        obs, _ = self.env.reset()

        for t in range(self.n_steps):
            obs_buf[t] = obs

            with torch.no_grad():
                obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                action, log_prob, _, value = self.policy.get_action_and_value(obs_t)

            action_np = action.cpu().numpy()[0]
            obs_next, reward, terminated, truncated, info = self.env.step(action_np)
            done = terminated or truncated

            action_buf[t]  = action_np
            logprob_buf[t] = log_prob.cpu().numpy()[0]
            reward_buf[t]  = reward
            done_buf[t]    = float(done)
            value_buf[t]   = value.cpu().numpy()[0, 0]

            ep_reward += reward
            ep_q.append(info["path_qber"])
            ep_v.append(info["violation"])
            ep_h.append(info["hops"])

            if done:
                ep_rewards.append(ep_reward)
                ep_qbers.append(np.mean(ep_q))
                ep_violations.append(np.mean(ep_v))
                ep_hops.append(np.mean(ep_h))
                ep_reward, ep_q, ep_v, ep_h = 0.0, [], [], []
                obs, _ = self.env.reset()
            else:
                obs = obs_next

            self.total_timesteps += 1

        # Compute bootstrap value for last step
        with torch.no_grad():
            obs_t       = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            last_value  = self.policy.get_value(obs_t).cpu().numpy()[0, 0]

        return (obs_buf, action_buf, logprob_buf, reward_buf, done_buf,
                value_buf, last_value,
                ep_rewards, ep_qbers, ep_violations, ep_hops)

    # ── GAE Computation ────────────────────────────────────────────────────

    def compute_gae(self, rewards, dones, values, last_value):
        """
        Compute Generalised Advantage Estimates (Eq. 6 in paper).

        A_t = Σ (γλ)^l δ_{t+l}
        δ_t = R_t + γ V(s_{t+1}) - V(s_t)
        """
        T         = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae  = 0.0

        for t in reversed(range(T)):
            next_val   = last_value if t == T - 1 else values[t + 1]
            next_done  = dones[t]
            delta      = rewards[t] + self.gamma * next_val * (1 - next_done) - values[t]
            last_gae   = delta + self.gamma * self.gae_lambda * (1 - next_done) * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    # ── PPO Update ─────────────────────────────────────────────────────────

    def ppo_update(self, obs_buf, action_buf, logprob_buf, advantages, returns):
        """
        Perform n_epochs of PPO updates using mini-batches.

        PPO clipped objective (Eq. 5 in paper):
        L_PPO = E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]
        """
        T = len(obs_buf)

        # Normalise advantages (reduces variance)
        adv_mean = advantages.mean()
        adv_std  = advantages.std() + 1e-8
        advantages_norm = (advantages - adv_mean) / adv_std

        # Convert to tensors
        obs_t     = torch.FloatTensor(obs_buf).to(self.device)
        action_t  = torch.LongTensor(action_buf).to(self.device)
        logprob_t = torch.FloatTensor(logprob_buf).to(self.device)
        adv_t     = torch.FloatTensor(advantages_norm).to(self.device)
        ret_t     = torch.FloatTensor(returns).to(self.device)

        policy_losses, value_losses, entropy_losses = [], [], []

        for _ in range(self.n_epochs):
            # Shuffle indices for mini-batch training
            indices = np.random.permutation(T)

            for start in range(0, T, self.batch_size):
                end  = min(start + self.batch_size, T)
                idx  = indices[start:end]

                # Get current policy outputs for sampled transitions
                _, new_log_prob, entropy, new_value = (
                    self.policy.get_action_and_value(
                        obs_t[idx], action_t[idx]
                    )
                )

                # Probability ratio r_t(θ) = π_θ(a|s) / π_old(a|s)
                log_ratio = new_log_prob - logprob_t[idx]
                ratio     = torch.exp(log_ratio)

                # Clipped PPO objective
                adv_batch    = adv_t[idx]
                policy_loss1 = -adv_batch * ratio
                policy_loss2 = -adv_batch * torch.clamp(
                    ratio, 1 - self.clip_range, 1 + self.clip_range
                )
                policy_loss  = torch.max(policy_loss1, policy_loss2).mean()

                # Value function loss (MSE)
                value_loss = nn.functional.mse_loss(
                    new_value.squeeze(), ret_t[idx]
                )

                # Entropy bonus (encourages exploration)
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.vf_coef  * value_loss
                    + self.ent_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(-entropy_loss.item())

        return {
            "policy_loss":  np.mean(policy_losses),
            "value_loss":   np.mean(value_losses),
            "entropy":      np.mean(entropy_losses),
        }

    # ── Main Training Loop ─────────────────────────────────────────────────

    def train(
        self,
        total_timesteps: int,
        log_interval:    int  = 2000,
        verbose:         bool = True,
    ) -> dict:
        """
        Run the full PPO training loop.

        Returns:
            Dictionary of training metrics for plotting and analysis.
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"  Training: {self.policy_name}")
            print(f"  Total timesteps: {total_timesteps:,}")
            print(f"{'='*60}")

        start_time = time.time()
        next_log   = log_interval

        while self.total_timesteps < total_timesteps:

            # Collect rollout
            (obs_buf, action_buf, logprob_buf, reward_buf, done_buf,
             value_buf, last_value,
             ep_rewards, ep_qbers, ep_violations, ep_hops) = (
                self.collect_rollout()
            )

            # Log episode statistics
            if ep_rewards:
                self.episode_rewards.extend(ep_rewards)
                self.episode_qbers.extend(ep_qbers)
                self.episode_violations.extend(ep_violations)
                self.episode_hops.extend(ep_hops)
                for _ in ep_rewards:
                    self.timesteps_log.append(self.total_timesteps)

            # Compute advantages and returns
            advantages, returns = self.compute_gae(
                reward_buf, done_buf, value_buf, last_value
            )

            # PPO update
            losses = self.ppo_update(
                obs_buf, action_buf, logprob_buf, advantages, returns
            )

            # Logging
            if self.total_timesteps >= next_log and ep_rewards and verbose:
                elapsed = time.time() - start_time
                recent  = min(20, len(self.episode_rewards))
                print(
                    f"  [{self.total_timesteps:>8,} steps | {elapsed:5.0f}s] "
                    f"reward={np.mean(self.episode_rewards[-recent:]):+7.2f} "
                    f"QBER={np.mean(self.episode_qbers[-recent:]):.4f} "
                    f"viol={np.mean(self.episode_violations[-recent:]):.3f} "
                    f"hops={np.mean(self.episode_hops[-recent:]):.2f}"
                )
                next_log += log_interval

        if verbose:
            elapsed = time.time() - start_time
            print(f"\n  ✓ Training complete in {elapsed:.1f}s")

        return {
            "timesteps":  self.timesteps_log,
            "rewards":    self.episode_rewards,
            "qbers":      self.episode_qbers,
            "violations": self.episode_violations,
            "hops":       self.episode_hops,
        }

    # ── Evaluation ─────────────────────────────────────────────────────────

    def evaluate(self, n_episodes: int = 30, verbose: bool = True) -> dict:
        """
        Evaluate trained policy deterministically over n_episodes.

        Returns per-episode and aggregate statistics.
        """
        rewards, qbers, skrs, violations, hops = [], [], [], [], []

        for ep in range(n_episodes):
            obs, _ = self.env.reset()
            ep_reward = 0.0
            ep_q, ep_s, ep_v, ep_h = [], [], [], []
            done = False

            while not done:
                with torch.no_grad():
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    # Deterministic: take argmax action
                    action_logits, _ = self.policy(obs_t) if hasattr(
                        self.policy, 'forward'
                    ) else (self.policy.actor(obs_t), None)

                    action = action_logits.argmax(dim=-1)

                obs, reward, terminated, truncated, info = self.env.step(
                    action.item()
                )
                done = terminated or truncated
                ep_reward += reward
                ep_q.append(info["path_qber"])
                ep_s.append(info["skr_norm"])
                ep_v.append(info["violation"])
                ep_h.append(info["hops"])

            rewards.append(ep_reward)
            qbers.append(np.mean(ep_q))
            skrs.append(np.mean(ep_s))
            violations.append(np.mean(ep_v))
            hops.append(np.mean(ep_h))

        results = {
            "mean_reward":         round(float(np.mean(rewards)),    3),
            "std_reward":          round(float(np.std(rewards)),     3),
            "mean_qber":           round(float(np.mean(qbers)),      4),
            "mean_skr_norm":       round(float(np.mean(skrs)),       4),
            "qber_violation_rate": round(float(np.mean(violations)), 4),
            "mean_hops":           round(float(np.mean(hops)),       2),
        }

        if verbose:
            print(f"\n  {self.policy_name} Evaluation ({n_episodes} episodes):")
            for k, v in results.items():
                print(f"    {k:<28}: {v}")

        return results
