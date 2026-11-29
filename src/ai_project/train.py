import random
from collections import defaultdict
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim

from .circuit import QuantumCircuitEnv

# Single-threaded PyTorch is faster on CPU for small 4-qubit VQC batches
torch.set_num_threads(1)


class FastReplayBuffer:
    """Pre-allocated NumPy ring buffer to avoid Python deque/zip overhead."""

    def __init__(self, capacity, obs_dim, n_actions):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.zeros((capacity, n_actions), dtype=bool)

    def push(self, state, action, reward, next_state, done, next_mask):
        self.states[self.ptr] = state
        self.actions[self.ptr, 0] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        self.next_masks[self.ptr] = next_mask

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.next_masks[idx],
        )


class DuelingVQCNet(nn.Module):
    """Data re-uploading VQC with Tanh angle scaling, Z+X readouts, and Dueling DQN head."""

    def __init__(self, n_qubits, n_layers, n_actions):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        self.input_layer = nn.Sequential(
            nn.Linear(8, n_qubits),
            nn.Tanh(),
        )
        self.weights = nn.Parameter(torch.randn(n_layers, n_qubits, 3) * 0.1)

        q_dim = 2 * n_qubits
        self.value_head = nn.Linear(q_dim, 1)
        self.advantage_head = nn.Linear(q_dim, n_actions)

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _vqc(inputs, weights):
            for l in range(n_layers):
                qml.AngleEmbedding(inputs * np.pi, wires=range(n_qubits))
                qml.StronglyEntanglingLayers(weights[l : l + 1], wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)] + [
                qml.expval(qml.PauliX(i)) for i in range(n_qubits)
            ]

        self._vqc = _vqc

    def forward(self, x):
        angles = self.input_layer(x)
        q_out = self._vqc(angles, self.weights)
        q_tensor = torch.stack(q_out, dim=-1).to(torch.float32)

        value = self.value_head(q_tensor)
        advantage = self.advantage_head(q_tensor)
        return value + (advantage - advantage.mean(dim=-1, keepdim=True))


def find_circuit(n_qubits, n_layers, episodes, target, max_steps=18, beta=0.15):
    env = QuantumCircuitEnv(target_state=target, max_steps=max_steps)
    n_actions = len(env.actions)

    policy_net = DuelingVQCNet(n_qubits, n_layers, n_actions)
    target_net = DuelingVQCNet(n_qubits, n_layers, n_actions)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(
        [
            {"params": [policy_net.weights], "lr": 0.0015},
            {"params": policy_net.input_layer.parameters(), "lr": 0.01},
            {"params": policy_net.value_head.parameters(), "lr": 0.015},
            {"params": policy_net.advantage_head.parameters(), "lr": 0.015},
        ]
    )
    loss_fn = nn.SmoothL1Loss()

    memory = FastReplayBuffer(capacity=30000, obs_dim=8, n_actions=n_actions)
    elite_memory = FastReplayBuffer(capacity=1000, obs_dim=8, n_actions=n_actions)

    # Count-based exploration table: maps quantized canonical state -> visit count
    visit_counts = defaultdict(int)

    batch_size = 32
    elite_batch_size = 4
    gamma = 0.99
    tau = 0.01
    epsilon = 1.0
    epsilon_min = 0.15
    epsilon_decay = 0.9985
    train_every_steps = 12

    best_fidelity = -1.0
    best_sequence = []
    total_steps = 0

    for episode in range(episodes):
        obs, info = env.reset()
        mask = info["action_mask"]
        done = False
        episode_reward = 0.0

        while not done:
            total_steps += 1
            valid_actions = np.flatnonzero(mask)

            if random.random() < epsilon:
                action = int(valid_actions[random.randrange(len(valid_actions))])
            else:
                with torch.no_grad():
                    obs_t = torch.from_numpy(obs)
                    q_vals = policy_net(obs_t)
                    q_vals[~torch.from_numpy(mask)] = -1e9
                    action = q_vals.argmax().item()

            next_obs, reward, terminated, truncated, info = env.step(action)
            next_mask = info["action_mask"]
            done = terminated or truncated

            # Intrinsic count-based novelty bonus: beta / sqrt(N(s'))
            state_key = np.round(next_obs, 3).tobytes()
            visit_counts[state_key] += 1
            intrinsic_bonus = beta / np.sqrt(visit_counts[state_key])
            total_reward = reward + intrinsic_bonus

            episode_reward += reward  # Log true environment reward

            memory.push(obs, action, total_reward, next_obs, float(terminated), next_mask)
            # Only save breakthroughs past the 0.9619 trap
            if info["fidelity"] >= 0.98:
                elite_memory.push(obs, action, total_reward, next_obs, float(terminated), next_mask)

            obs = next_obs
            mask = next_mask

            if (info["fidelity"] > best_fidelity + 1e-6) or (
                abs(info["fidelity"] - best_fidelity) <= 1e-6
                and len(env.gate_sequence) < len(best_sequence)
            ):
                best_fidelity = info["fidelity"]
                best_sequence = env.gate_sequence.copy()

            # Dueling Double DQN update with Elite Buffer mixing
            if memory.size >= batch_size and total_steps % train_every_steps == 0:
                n_elite = min(elite_batch_size, elite_memory.size)
                s, a, r, ns, d, nm = memory.sample(batch_size - n_elite)

                if n_elite > 0:
                    es, ea, er, ens, ed, enm = elite_memory.sample(n_elite)
                    s = np.concatenate((s, es), axis=0)
                    a = np.concatenate((a, ea), axis=0)
                    r = np.concatenate((r, er), axis=0)
                    ns = np.concatenate((ns, ens), axis=0)
                    d = np.concatenate((d, ed), axis=0)
                    nm = np.concatenate((nm, enm), axis=0)

                states_t = torch.from_numpy(s)
                actions_t = torch.from_numpy(a)
                rewards_t = torch.from_numpy(r)
                next_states_t = torch.from_numpy(ns)
                dones_t = torch.from_numpy(d)
                next_masks_t = torch.from_numpy(nm)

                current_q = policy_net(states_t).gather(1, actions_t).squeeze(1)

                with torch.no_grad():
                    next_policy_q = policy_net(next_states_t)
                    next_policy_q[~next_masks_t] = -1e9
                    best_next_actions = next_policy_q.argmax(1, keepdim=True)
                    next_q = target_net(next_states_t).gather(1, best_next_actions).squeeze(1)
                    target_q = rewards_t + gamma * next_q * (1.0 - dones_t)

                loss = loss_fn(current_q, target_q)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                optimizer.step()

                with torch.no_grad():
                    for target_p, policy_p in zip(target_net.parameters(), policy_net.parameters()):
                        target_p.lerp_(policy_p, tau)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if (episode + 1) % 25 == 0 or info["fidelity"] >= 0.99:
            print(
                f"Episode {episode + 1:4d} | Fid: {info['fidelity']:.4f} | "
                f"Best: {best_fidelity:.4f} (len {len(best_sequence)}) | "
                f"States: {len(visit_counts)} | Eps: {epsilon:.2f} | Reward: {episode_reward:.2f}"
            )

    print(f"\nBest Fidelity Achieved: {best_fidelity:.4f}")
    print("Best Gate Sequence:", [env.actions[idx][0] for idx in best_sequence])
    return best_sequence, best_fidelity, env