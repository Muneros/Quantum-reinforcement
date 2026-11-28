import random
from collections import deque
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim

from .circuit import QuantumCircuitEnv


def find_circuit(n_qubits, n_layers, episodes, target):
    env = QuantumCircuitEnv(target_state=target, max_steps=12)
    n_actions = len(env.actions)  # 12 with RY enabled

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def vqc(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    def build_model():
        qlayer = qml.qnn.TorchLayer(vqc, weight_shapes)
        return nn.Sequential(
            nn.Linear(8, n_qubits),
            qlayer,
            nn.Linear(n_qubits, n_actions),
        )

    policy_net = build_model()
    target_net = build_model()
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=0.003)
    loss_fn = nn.SmoothL1Loss()

    # DQN hyperparameters (tuned for CPU + VQC speed)
    memory = deque(maxlen=10000)
    batch_size = 16
    gamma = 0.99
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.997  # ~1000 episodes to hit 0.05
    target_update_freq = 50
    train_every_steps = 4

    best_fidelity = -1.0
    best_sequence = []
    total_steps = 0

    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            total_steps += 1

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    obs_tensor = torch.tensor(obs, dtype=torch.float32)
                    q_values = policy_net(obs_tensor)
                    action = q_values.argmax().item()

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward

            # Store transition (use terminated, not truncated, for Bellman bootstrap)
            memory.append((obs, action, reward, next_obs, float(terminated)))
            obs = next_obs

            if (info["fidelity"] > best_fidelity + 1e-6) or (
                abs(info["fidelity"] - best_fidelity) <= 1e-6
                and len(env.gate_sequence) < len(best_sequence)
            ):
                best_fidelity = info["fidelity"]
                best_sequence = env.gate_sequence.copy()

            # Train on a mini-batch every N steps
            if len(memory) >= batch_size and total_steps % train_every_steps == 0:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)

                states_t = torch.tensor(np.array(states), dtype=torch.float32)
                actions_t = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
                rewards_t = torch.tensor(rewards, dtype=torch.float32)
                next_states_t = torch.tensor(np.array(next_states), dtype=torch.float32)
                dones_t = torch.tensor(dones, dtype=torch.float32)

                # Current Q(s, a)
                current_q = policy_net(states_t).gather(1, actions_t).squeeze(1)

                # Target: r + gamma * max_a' Q_target(s', a') * (1 - done)
                with torch.no_grad():
                    next_q = target_net(next_states_t).max(1)[0]
                    target_q = rewards_t + gamma * next_q * (1.0 - dones_t)

                loss = loss_fn(current_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                optimizer.step()

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if (episode + 1) % target_update_freq == 0:
            target_net.load_state_dict(policy_net.state_dict())

        print(
            f"Episode {episode:4d} | Fid: {info['fidelity']:.4f} | "
            f"Best: {best_fidelity:.4f} | Eps: {epsilon:.2f} | Reward: {episode_reward:.2f}"
        )

    print(f"\nBest Fidelity Achieved: {best_fidelity:.4f}")
    print("Best Gate Sequence:", [env.actions[idx][0] for idx in best_sequence])
    return best_sequence, best_fidelity, env