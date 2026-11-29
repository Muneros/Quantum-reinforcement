import numpy as np
import pennylane as qml


class QuantumCircuitEnv:
    def __init__(self, target_state, max_steps=18):
        self.n_qubits = 2
        self.target_state = np.array(target_state, dtype=np.complex128)
        self.target_state /= np.linalg.norm(self.target_state)
        self.max_steps = max_steps

        # [UPDATED] Actions — expanded from 12 gates (with RY±) to 14 symmetric gates: Clifford + T/T† + P(±π/8)
        self.actions = [
            ("H(0)", lambda: qml.Hadamard(wires=0)),
            ("H(1)", lambda: qml.Hadamard(wires=1)),
            ("X(0)", lambda: qml.PauliX(wires=0)),
            ("X(1)", lambda: qml.PauliX(wires=1)),
            ("T(0)", lambda: qml.T(wires=0)),
            ("T(1)", lambda: qml.T(wires=1)),
            ("Tdg(0)", lambda: qml.adjoint(qml.T)(wires=0)),
            ("Tdg(1)", lambda: qml.adjoint(qml.T)(wires=1)),
            ("P8(0)", lambda: qml.PhaseShift(np.pi / 8, wires=0)),
            ("P8(1)", lambda: qml.PhaseShift(np.pi / 8, wires=1)),
            ("P8dg(0)", lambda: qml.PhaseShift(-np.pi / 8, wires=0)),
            ("P8dg(1)", lambda: qml.PhaseShift(-np.pi / 8, wires=1)),
            ("CNOT(0,1)", lambda: qml.CNOT(wires=[0, 1])),
            ("CNOT(1,0)", lambda: qml.CNOT(wires=[1, 0])),
        ]

       #No longer works on gymnasium, rather numpy computation for faster computation

        # Pre-compute stacked (14, 4, 4) unitary tensor for fast vectorized NumPy ops (replaces running QNode every step)
        self.gate_matrices = np.stack(
            [
                np.array(qml.matrix(gate_fn(), wire_order=[0, 1]), dtype=np.complex128)
                for _, gate_fn in self.actions
            ],
            axis=0,
        )

        # Map gates to their inverses
        self.inverse_of = {
            0: 0,    # H(0)
            1: 1,    # H(1)
            2: 2,    # X(0)
            3: 3,    # X(1)
            4: 6,    # T(0) <-> Tdg(0)
            6: 4,
            5: 7,    # T(1) <-> Tdg(1)
            7: 5,
            8: 10,   # P8(0) <-> P8dg(0)
            10: 8,
            9: 11,   # P8(1) <-> P8dg(1)
            11: 9,
            12: 12,  # CNOT(0,1)
            13: 13,  # CNOT(1,0)
        }

        #Kept for visualizations
        self.dev = qml.device("default.qubit", wires=self.n_qubits)

        @qml.qnode(self.dev)
        def _circuit(gate_indices):
            for idx in gate_indices:
                self.actions[idx][1]()
            return qml.state()

        self.circuit = _circuit
        self.reset()
    #Staticmethod since it doesn't need self - lets beam search normalize any candidate state without messing with env.state 
    @staticmethod
    def canonical_obs(state):
       
        nz = np.flatnonzero(np.abs(state) > 1e-4)
        idx = int(nz[0]) if len(nz) > 0 else 0
        canonical = state * np.exp(-1j * np.angle(state[idx]))
        #  2 qubits -> 4 real, 4 imaginary floats for PyTorch
        return np.concatenate([canonical.real, canonical.imag]).astype(np.float32)

    def _get_obs(self):
        # Make the complex state into real floats for PyTorch (now canonicalized first)
        return self.canonical_obs(self.state)

    def _compute_fidelity(self, state):
        return float(np.abs(np.vdot(self.target_state, state)) ** 2)

    # Vectorized mask blocking useless moves
    def get_valid_action_mask(self):
        candidates = self.gate_matrices @ self.state
        overlaps = np.abs(candidates @ self.state.conj())
        mask = overlaps < (1.0 - 1e-6)

        if self.gate_sequence:
            prev_action = self.gate_sequence[-1]
            mask[self.inverse_of[prev_action]] = False

        if not mask.any():
            mask[:] = True
        return mask

    # eset after episode and get fidelity so it can be later subtracted for future rewards - meaning the model will not want to stall
    def reset(self):
        self.gate_sequence = []
        self.state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        self.prev_fidelity = self._compute_fidelity(self.state)
        return self._get_obs(), {
            "fidelity": self.prev_fidelity,
            "action_mask": self.get_valid_action_mask(),
        }

    # Step in episode
    def step(self, action):
        self.gate_sequence.append(action)

        #Run and update (
        self.state = self.gate_matrices[action] @ self.state
        fidelity = self._compute_fidelity(self.state)

        #Rewards: linear progress minus step penalty
        reward = (fidelity - self.prev_fidelity) - 0.02

        #  Check stopping conditions
        terminated = False
        if fidelity >= 0.99:  # Goal reached
            #Big bonus for fidelity reached
            reward += 10.0 + 0.2 * (self.max_steps - len(self.gate_sequence))
            terminated = True

        truncated = len(self.gate_sequence) >= self.max_steps  # Step limit 
        self.prev_fidelity = fidelity

        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            {
                "fidelity": fidelity,
                "action_mask": self.get_valid_action_mask(),
            },
        )