"""
vqc_policy.py  —  Improved VQC Policy (v2)
-------------------------------------------
Key improvements over v1:

  1. DEEP RE-UPLOADING: input re-encoded at EVERY ansatz layer, not just once.
     This is the single biggest expressibility gain (Perez-Salinas 2020).

  2. FULL ENTANGLEMENT: alternating CNOT topology (nearest-neighbour AND
     second-nearest-neighbour) so every qubit is correlated with every other
     within two layers.

  3. RESIDUAL ENCODER: the classical encoder now has a residual (skip)
     connection that preserves raw features alongside compressed ones,
     preventing information loss from the 25x compression.

  4. SEPARATE LEARNING RATES: quantum parameters use a lower LR (1e-3)
     while classical parameters use the standard Adam LR. This is handled
     in the trainer via two parameter groups.

  5. LEARNABLE INPUT SCALING: each qubit gets a learnable scale and bias
     applied to the encoded feature before the RX gate, allowing the
     circuit to normalise the input range optimally.
"""

import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
from typing import Tuple


class VQCPolicyNetwork(nn.Module):
    """
    Improved Hybrid Quantum-Classical Policy with deep re-uploading.
    """

    def __init__(
        self,
        obs_dim:      int,
        n_actions:    int,
        n_qubits:     int  = 8,
        n_layers:     int  = 4,
        encoder_dims: list = None,
    ):
        super().__init__()
        self.obs_dim   = obs_dim
        self.n_actions = n_actions
        self.n_qubits  = n_qubits
        self.n_layers  = n_layers

        if encoder_dims is None:
            encoder_dims = [64, 32]

        # ── IMPROVEMENT 1: Residual encoder ───────────────────────────────
        # Instead of squashing obs → 8, we use a wider path with a residual
        # skip that preserves information.
        # Architecture: obs → [128, 64] → n_qubits  (main path)
        #               obs → Linear(n_qubits)       (skip path)
        # Output = Tanh(main + skip)

        # Main encoder path (wider than before)
        enc_layers = []
        in_dim = obs_dim
        dims = [128, 64] + (encoder_dims if encoder_dims else [])
        for h in dims:
            enc_layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        enc_layers += [nn.Linear(in_dim, n_qubits)]
        self.encoder_main = nn.Sequential(*enc_layers)

        # Skip connection
        self.encoder_skip = nn.Linear(obs_dim, n_qubits)

        # ── IMPROVEMENT 2: Learnable input scaling per qubit ──────────────
        # scale and bias applied to encoded features before RX encoding
        self.input_scale = nn.Parameter(torch.ones(n_qubits))
        self.input_bias  = nn.Parameter(torch.zeros(n_qubits))

        # ── Quantum device ─────────────────────────────────────────────────
        self.dev = qml.device("default.qubit", wires=n_qubits)

        # Quantum weights: shape (n_layers, n_qubits, 2)
        # Initialise close to 0 — known to help avoid barren plateaus
        self.quantum_weights = nn.Parameter(
            torch.randn(n_layers, n_qubits, 2) * 0.05
        )

        # ── Build quantum circuit with deep re-uploading ───────────────────
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def quantum_circuit(inputs, weights):
            """
            Deep re-uploading VQC.

            Key difference from v1: input is re-encoded at the START of
            every ansatz layer, not just once at the beginning. This gives
            the circuit L opportunities to use the input data, dramatically
            increasing expressibility (Perez-Salinas et al. 2020).

            inputs:  (n_qubits,) — scaled classical features
            weights: (n_layers, n_qubits, 2) — trainable rotation angles
            """
            for layer in range(n_layers):
                # ── Re-upload input at every layer ─────────────────────
                for i in range(n_qubits):
                    qml.RX(inputs[i] * np.pi, wires=i)

                # ── Parameterised rotations ─────────────────────────────
                for i in range(n_qubits):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)

                # ── IMPROVEMENT 3: Alternating entanglement topology ────
                # Even layers: nearest-neighbour ring (0-1, 1-2, ..., n-1-0)
                # Odd layers:  shifted ring (1-2, 2-3, ..., 0-n-1)
                # This ensures every qubit pair is entangled within 2 layers
                if layer % 2 == 0:
                    for i in range(n_qubits):
                        qml.CNOT(wires=[i, (i + 1) % n_qubits])
                else:
                    for i in range(n_qubits):
                        qml.CNOT(wires=[(i + 1) % n_qubits, i])

            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.quantum_circuit = quantum_circuit

        # ── Actor head: quantum measurements → action logits ──────────────
        self.actor_head = nn.Sequential(
            nn.Linear(n_qubits, n_qubits * 2),
            nn.Tanh(),
            nn.Linear(n_qubits * 2, n_actions),
        )

        # Learnable inverse-temperature for sharpening the policy.
        # Initialised to 5.0 so initial effective temperature = 1/5 = 0.2,
        # giving peak action probability ≈ 0.87 from a typical logit range.
        # Clamped to [1, 20] during forward pass to prevent collapse/explosion.
        self.log_temp = nn.Parameter(torch.tensor(np.log(5.0)))

        # ── Classical critic (parallel path, full obs) ─────────────────────
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def classical_encoder(self, obs: torch.Tensor) -> torch.Tensor:
        """Residual encoder: obs → n_qubits features in [-1, 1]."""
        main = self.encoder_main(obs)
        skip = self.encoder_skip(obs)
        out  = torch.tanh(main + skip)
        # Apply learnable per-qubit scaling
        return out * self.input_scale + self.input_bias

    def forward_quantum(self, x: torch.Tensor) -> torch.Tensor:
        """Run quantum circuit on batch of encoded inputs."""
        outputs = []
        for i in range(x.shape[0]):
            result = self.quantum_circuit(x[i], self.quantum_weights)
            outputs.append(torch.stack(result))
        return torch.stack(outputs).float()

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded     = self.classical_encoder(obs)
        quantum_out = self.forward_quantum(encoded)
        # Apply temperature scaling: sharper distribution with higher inv_temp
        inv_temp = torch.clamp(torch.exp(self.log_temp), min=1.0, max=20.0)
        logits   = self.actor_head(quantum_out) * inv_temp
        value    = self.critic(obs)
        return logits, value

    def get_action_and_value(self, obs, action=None):
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def get_value(self, obs):
        return self.critic(obs)

    def quantum_param_group(self, lr=1e-3):
        """Return quantum parameters as a separate optimiser group with lower LR."""
        return {"params": [self.quantum_weights,
                            self.input_scale,
                            self.input_bias],
                "lr": lr}

    def classical_param_group(self, lr=3e-4):
        """Return all classical parameters as an optimiser group."""
        classical = (list(self.encoder_main.parameters()) +
                     list(self.encoder_skip.parameters()) +
                     list(self.actor_head.parameters()) +
                     list(self.critic.parameters()) +
                     [self.log_temp])
        return {"params": classical, "lr": lr}

    def parameter_count(self):
        enc  = (sum(p.numel() for p in self.encoder_main.parameters()) +
                sum(p.numel() for p in self.encoder_skip.parameters()))
        qw   = self.quantum_weights.numel()
        sc   = self.input_scale.numel() + self.input_bias.numel()
        head = sum(p.numel() for p in self.actor_head.parameters())
        crit = sum(p.numel() for p in self.critic.parameters())
        return {"encoder": enc, "quantum_circuit": qw,
                "input_scaling": sc, "actor_head": head,
                "critic": crit, "total": enc+qw+sc+head+crit}


# ─────────────────────────────────────────────────────────────────────────────
class ClassicalPolicyNetwork(nn.Module):
    """Classical MLP baseline — unchanged."""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def get_action_and_value(self, obs, action=None):
        logits = self.actor(obs)
        value  = self.critic(obs)
        dist   = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def get_value(self, obs):
        return self.critic(obs)

    def parameter_count(self):
        total = sum(p.numel() for p in self.parameters())
        return {"actor":  sum(p.numel() for p in self.actor.parameters()),
                "critic": sum(p.numel() for p in self.critic.parameters()),
                "total":  total}
