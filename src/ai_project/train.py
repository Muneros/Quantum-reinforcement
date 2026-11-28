import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt

from .circuit import QuantumCircuitEnv
#for batch learning, so the reward doesnt get nuked after trying to optimalize the circuit
batch_size = 10
batch_loss = 0
#qubits for vcq specifically --- doesn't change anything for enviroment
def find_circuit(n_qubits,n_layers,episodes,target):
    
    

    #Create a n cubit state vector simulator
    dev = qml.device("default.qubit", wires=n_qubits)
    #Initiate circuit
    @qml.qnode(dev, interface="torch")

    #Circuit - Angle embedding turns inputs into angles, StronglyEntanglingLayers basically makes the whole thing weighted, and the vcq returns 
    #Observations we got by applying Pauli Z matrix
    def vqc(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    #weights for n layers n qubits and 3 degrees of freedom
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    #quantum layer definition
    qlayer = qml.qnn.TorchLayer(vqc, weight_shapes)

    model = nn.Sequential(
        nn.Linear(8, n_qubits),   # 8 obs floats -> 4 qubits
        qlayer,                   # 4 qubits -> 4 measurements
        nn.Linear(n_qubits, 12),  # 4 measurements -> 12 gate scores
    )
    #PyTorch Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.003)

    #Enviroment creation
    
    env = QuantumCircuitEnv(target_state=target, max_steps=12)
    #recording best sequence for plotting
    best_fidelity = -1.0
    best_sequence = []
    # training Loop
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False

        log_probs = []
        rewards = []

        
        while not done:
            # Turn np array into PyTorch tensor
            obs_tensor = torch.tensor(obs, dtype=torch.float32)

            # Forward pass -> pick a gate
            logits = model(obs_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()

            # Act on the environment (use .item() to convert tensor -> int)
            obs, reward, terminated, truncated, info = env.step(action.item())
            done = terminated or truncated

            if (info["fidelity"] > best_fidelity + 1e-6) or (
                abs(info["fidelity"] - best_fidelity) <= 1e-6
                and len(env.gate_sequence) < len(best_sequence)):
                best_fidelity = info["fidelity"]
                best_sequence = env.gate_sequence.copy()

            # Save for the end-of-episode update
            log_probs.append(dist.log_prob(action))
            rewards.append(reward)

        
        # Calculate total future reward (return) for each step
        returns = []
        
        G = 0
        for r in reversed(rewards):
            G = r + 0.99 * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        

        # REINFORCE loss: stack log_probs into one tensor and multiply by returns
        loss = -(torch.stack(log_probs) * returns).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        
        print(f"Episode {episode:3d} | Final Fidelity: {info['fidelity']:.4f} | Total Reward: {sum(rewards):.2f}")

    print(f"\nBest Fidelity Achieved: {best_fidelity:.4f}")
    print("Best Gate Sequence:", [env.actions[idx][0] for idx in best_sequence])
    return best_sequence,best_fidelity,env






