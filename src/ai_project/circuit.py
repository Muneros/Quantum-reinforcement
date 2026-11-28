import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pennylane as qml

#Class for the enviroment with ability to choose a gate for each step
class QuantumCircuitEnv(gym.Env):
    def __init__(self, target_state, max_steps=10):
        super().__init__()
        self.n_qubits = 2
        self.target_state = np.array(target_state, dtype=complex)
        self.max_steps = max_steps
        angle = np.pi / 8
        #Actions
        self.actions = [
            ("H(0)", qml.Hadamard, 0),
            ("H(1)", qml.Hadamard, 1),
            ("X(0)", qml.PauliX, 0),
            ("X(1)", qml.PauliX, 1),
            ("T(0)", qml.T, 0),
            ("T(1)", qml.T, 1),
            ("CNOT(0,1)", qml.CNOT, [0, 1]),
            ("CNOT(1,0)", qml.CNOT, [1, 0]),
            #("RY+(0)", lambda wires: qml.RY(angle, wires=wires), 0),
            #("RY-(0)", lambda wires: qml.RY(-angle, wires=wires), 0),
            ("RY+(1)", lambda wires: qml.RY(angle, wires=wires), 1),
            ("RY-(1)", lambda wires: qml.RY(-angle, wires=wires), 1),
        ]
        #Choose one action out of the possible ones
        self.action_space = spaces.Discrete(len(self.actions))

        #2 qubits - 4 real 4 imaginary observations
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2 * (2**self.n_qubits),), dtype=np.float32
        )

        #Sumulation circuit
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        #Simulate circuit/state for the circuit so far
        @qml.qnode(self.dev)
        def circuit(gate_indices):
            for idx in gate_indices:
                _, gate_fn, wires = self.actions[idx]
                gate_fn(wires=wires)
            return qml.state()

        self.circuit = circuit
        self.gate_sequence = []
        self.steps = 0

    def _get_obs(self, state):
        #Make the complex state into real floats for pytorch
        return np.concatenate([state.real, state.imag]).astype(np.float32)
    #Reset after episode and get fidelity so it can be later subtracted for future rewards - meaning the model will not want to stall
    def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.gate_sequence = []
            self.steps = 0

            
            state = self.circuit(self.gate_sequence)
            
            self.prev_fidelity = float(np.abs(np.vdot(self.target_state, state)) ** 2)

            return self._get_obs(state), {}
    #step in episode
    def step(self, action):
        self.gate_sequence.append(action)
        self.steps += 1

        #run and update 
        state = self.circuit(self.gate_sequence)
        fidelity = float(np.abs(np.vdot(self.target_state, state)) ** 2)
        #Nonlinear Fidelity so the harder steps are rewarded more
        shaped_fid = fidelity ** 2
        prev_shaped_fid = self.prev_fidelity ** 2

        # Check stopping conditions
        terminated = fidelity >= 0.99          # Goal reached
        truncated = self.steps >= self.max_steps  # Step limit

        #rewards
        reward = (shaped_fid - prev_shaped_fid) - 0.02
        self.prev_fidelity = fidelity
        if terminated:
            reward += 5.0
    
        info = {"fidelity": fidelity, "gate": self.actions[action][0]}
        return self._get_obs(state), reward, terminated, truncated, info



