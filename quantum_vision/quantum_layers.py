"""
Quantum Circuit Layers for Hybrid Quantum-Classical Vision Models.

Supports:
1. PennyLane backend (`default.qubit` with PyTorch autograd via `qml.qnn.TorchLayer`)
2. Pure-PyTorch differentiable Statevector Simulator fallback (if PennyLane is not installed
   or when fast batched statevector simulation is selected).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

try:
    import pennylane as qml

    PENNYLANE_AVAILABLE = True
except ImportError:
    qml = None
    PENNYLANE_AVAILABLE = False


AnsatzType = Literal["StronglyEntangling", "HardwareEfficient", "QCNN"]
EncodingType = Literal["Angle", "IQP"]


class TorchStatevectorQuantumLayer(nn.Module):
    """
    Pure-PyTorch differentiable quantum circuit simulator.
    Simulates n_qubits statevector evolution with:
      - Angle or IQP feature encoding
      - Parameterized Ry/Rz rotations + CNOT ring / QCNN entanglement
      - Pauli-Z expectation values <Z_i> for each qubit
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: AnsatzType = "StronglyEntangling",
        encoding: EncodingType = "Angle",
    ) -> None:
        super().__init__()
        if n_qubits < 2 or n_qubits > 10:
            raise ValueError("n_qubits must be between 2 and 10 for statevector simulation.")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.ansatz = ansatz
        self.encoding = encoding

        # 2 rotation parameters (RY, RZ) per qubit per layer
        self.weights = nn.Parameter(torch.randn(n_layers, n_qubits, 2) * 0.25)

        # Precompute Pauli-Z diagonal signs for each qubit: shape (n_qubits, 2^n_qubits)
        dim = 1 << n_qubits
        states = torch.arange(dim, dtype=torch.long)
        z_diags = []
        for q in range(n_qubits):
            bit = (states >> (n_qubits - 1 - q)) & 1
            z_diags.append(torch.where(bit == 0, 1.0, -1.0))
        self.register_buffer("z_diags", torch.stack(z_diags, dim=0))  # (n_qubits, dim)

    def _apply_single_qubit_ry(self, state: torch.Tensor, qubit: int, theta: torch.Tensor) -> torch.Tensor:
        """Apply RY(theta) on `qubit` for batched complex state (B, 2^n)."""
        batch_size = state.shape[0]
        half_c = torch.cos(theta / 2.0).unsqueeze(-1)  # (B, 1)
        half_s = torch.sin(theta / 2.0).unsqueeze(-1)  # (B, 1)

        # Reshape to isolate target qubit axis
        left = 1 << qubit
        right = 1 << (self.n_qubits - 1 - qubit)
        reshaped = state.view(batch_size, left, 2, right)
        s0 = reshaped[:, :, 0, :]
        s1 = reshaped[:, :, 1, :]

        c = half_c.view(batch_size, 1, 1)
        s = half_s.view(batch_size, 1, 1)

        new_s0 = c * s0 - s * s1
        new_s1 = s * s0 + c * s1
        out = torch.stack([new_s0, new_s1], dim=2)
        return out.reshape(batch_size, -1)

    def _apply_single_qubit_rz(self, state: torch.Tensor, qubit: int, theta: torch.Tensor) -> torch.Tensor:
        """Apply RZ(theta) on `qubit` for batched complex state (B, 2^n)."""
        batch_size = state.shape[0]
        phase0 = torch.exp(-0.5j * theta).view(batch_size, 1, 1)
        phase1 = torch.exp(0.5j * theta).view(batch_size, 1, 1)

        left = 1 << qubit
        right = 1 << (self.n_qubits - 1 - qubit)
        reshaped = state.view(batch_size, left, 2, right)
        s0 = reshaped[:, :, 0, :] * phase0
        s1 = reshaped[:, :, 1, :] * phase1
        return torch.stack([s0, s1], dim=2).reshape(batch_size, -1)

    def _apply_cnot(self, state: torch.Tensor, control: int, target: int) -> torch.Tensor:
        """Apply CNOT(control -> target) using index permutation."""
        dim = 1 << self.n_qubits
        idx = torch.arange(dim, device=state.device)
        ctrl_mask = 1 << (self.n_qubits - 1 - control)
        tgt_mask = 1 << (self.n_qubits - 1 - target)
        # Flip target bit where control bit is 1
        perm = torch.where((idx & ctrl_mask) != 0, idx ^ tgt_mask, idx)
        return state[:, perm]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, n_qubits) with values typically in [-pi, pi].
        Returns:
            Expectation values <Z_i> of shape (B, n_qubits) in [-1, 1].
        """
        batch_size = x.shape[0]
        dim = 1 << self.n_qubits

        # Initialize |0...0> state
        state = torch.zeros(batch_size, dim, dtype=torch.complex64, device=x.device)
        state[:, 0] = 1.0 + 0.0j

        # Feature Encoding
        for q in range(self.n_qubits):
            state = self._apply_single_qubit_ry(state, q, x[:, q])
            if self.encoding == "IQP":
                state = self._apply_single_qubit_rz(state, q, x[:, q] * x[:, (q + 1) % self.n_qubits])

        # Variational Ansatz Layers
        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                ry_angle = self.weights[layer, q, 0].expand(batch_size)
                rz_angle = self.weights[layer, q, 1].expand(batch_size)
                state = self._apply_single_qubit_ry(state, q, ry_angle)
                state = self._apply_single_qubit_rz(state, q, rz_angle)

            if self.ansatz == "QCNN":
                # Local 2-qubit conv + stride-2 pooling entanglement
                step = 1 if layer % 2 == 0 else 2
                for q in range(0, self.n_qubits - step, step * 2):
                    state = self._apply_cnot(state, q, (q + step) % self.n_qubits)
                for q in range(1, self.n_qubits - 1, 2):
                    state = self._apply_cnot(state, q, (q + 1) % self.n_qubits)
            elif self.ansatz == "StronglyEntangling":
                shift = (layer % (self.n_qubits - 1)) + 1
                for q in range(self.n_qubits):
                    state = self._apply_cnot(state, q, (q + shift) % self.n_qubits)
            else:  # HardwareEfficient
                for q in range(self.n_qubits - 1):
                    state = self._apply_cnot(state, q, q + 1)

        # Measurement: Pauli-Z expectation values
        probs = (state.real ** 2) + (state.imag ** 2)  # (B, dim)
        exp_vals = torch.matmul(probs, self.z_diags.t())  # (B, n_qubits)
        return exp_vals


def build_quantum_layer(
    n_qubits: int = 4,
    n_layers: int = 2,
    ansatz: AnsatzType = "StronglyEntangling",
    encoding: EncodingType = "Angle",
    backend: str = "auto",
) -> tuple[nn.Module, str]:
    """
    Factory that builds a differentiable Quantum Circuit Layer.

    Returns:
        (layer_module, active_backend_name)
    """
    use_pennylane = (backend == "pennylane") or (backend == "auto" and PENNYLANE_AVAILABLE)

    if use_pennylane and PENNYLANE_AVAILABLE:
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch")
        def circuit(inputs, weights):
            if encoding == "IQP":
                qml.IQPEmbedding(features=inputs, wires=range(n_qubits), n_repeats=1)
            else:
                qml.AngleEmbedding(features=inputs, wires=range(n_qubits), rotation="Y")

            if ansatz == "StronglyEntangling":
                qml.StronglyEntanglingLayers(weights=weights, wires=range(n_qubits))
            else:
                for l in range(n_layers):
                    for q in range(n_qubits):
                        qml.RY(weights[l, q, 0], wires=q)
                        qml.RZ(weights[l, q, 1], wires=q)
                    if ansatz == "QCNN":
                        for q in range(0, n_qubits - 1, 2):
                            qml.CNOT(wires=[q, q + 1])
                        for q in range(1, n_qubits - 1, 2):
                            qml.CNOT(wires=[q, q + 1])
                    else:
                        for q in range(n_qubits - 1):
                            qml.CNOT(wires=[q, q + 1])

            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3 if ansatz == "StronglyEntangling" else 2)}
        layer = qml.qnn.TorchLayer(circuit, weight_shapes)
        return layer, "pennylane:default.qubit"

    layer = TorchStatevectorQuantumLayer(
        n_qubits=n_qubits,
        n_layers=n_layers,
        ansatz=ansatz,
        encoding=encoding,
    )
    return layer, "torch:statevector"
