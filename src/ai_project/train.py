import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .circuit import QuantumCircuitEnv

# Faster computation - optional
torch.set_num_threads(1)

#VQC actor
class VQCActor(nn.Module):


    def __init__(self, n_qubits, n_layers, n_actions):
        #Initialize function
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        #Takes input and makes it usable for VQC
        self.input_layer = nn.Sequential(
            nn.Linear(8, n_qubits),
            nn.Tanh(),
        )
        #Initialize weights
        self.weights = nn.Parameter(torch.randn(n_layers, n_qubits, 3) * 0.1)
        #initialize policy function
        self.policy_head = nn.Linear(2 * n_qubits, n_actions)
#       #Initialize enviroment
        dev = qml.device("default.qubit", wires=n_qubits)
        #Build the VQC node for the actor 
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _vqc(inputs, weights):
            for l in range(n_layers):
                #Turn the input into angle embeddings
                qml.AngleEmbedding(inputs * np.pi, wires=range(n_qubits))
                #Apply weights
                qml.StronglyEntanglingLayers(weights[l : l + 1], wires=range(n_qubits))
                #Return measurements with PauliZ and PauliX
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)] + [
                qml.expval(qml.PauliX(i)) for i in range(n_qubits)
            ]

        self._vqc = _vqc

    def forward(self, x):
        #input - 8 dim state into rotation angles in [-1,1]
        angles = self.input_layer(x)
        #output - expected values from pauli Z and X - Pauli Z for Bloch sphere and Pauli X for phase
        q_out = self._vqc(angles, self.weights)
        #list of measurements into a single float32 PyTorch tensor
        q_tensor = torch.stack(q_out, dim=-1).to(torch.float32)
        # Map quantum measurements to raw action logits (one score per gate) - logits are raw unnormalized scores
        return self.policy_head(q_tensor)

    def get_dist(self, x, mask):
        #get logits
        logits = self.forward(x)
        #apply mask to them - ~mask - marks invalid moves such as moves that change nothing or just negate the previous move
        masked_logits = logits.masked_fill(~mask, -1e9)
        # Wrap in a Categorical distribution (handles softmax, .sample(), .log_prob(), .entropy())
        return Categorical(logits=masked_logits)


class ClassicalCritic(nn.Module):
    
    #Critic for the VQC agent
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            #Qubit state ---> hidden layer
            nn.Linear(8, hidden_dim),
            #Tahnh rather than ReLU for PPO
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            #output is predicted reward
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        #turn it intu actual 1 dim tensor rather than (64,1)
        return self.net(x).squeeze(-1)


def vqc_bidirectional_beam_search(actor, env, beam_width=256, max_half_depth=6):
    #Meet in the middle search, you start looking from initial state to target and from target to initial state and meet in the middle
    #Instead of 1 8 gate search it 2 4 gate searches which is important as the algorithm's upper bound is exponential
    actor.eval()
    #Initial states definition
    init_state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    target_state = env.target_state.copy()
    #We need state keys since many states with same values may be represented differently
    def key_of(state):
        #canonical obs - makes the state the same despite different representation, the values are also rounded to 3 decimal points
        return np.round(env.canonical_obs(state), 3).tobytes()
    #Initialize keys for target and initial state
    init_key = key_of(init_state)
    target_key = key_of(target_state)
    # Trivial case: already at target (0 gates needed, fidelity = 1.0)
    if init_key == target_key:
        return [], 1.0
    # Lookup tables for Meet-in-the-Middle: {state_key: (state_vector, gate_sequence)}
    fwd_all = {init_key: (init_state, [])}
    bwd_all = {target_key: (target_state, [])}

    fwd_beam = [(0.0, init_state, [])]
    bwd_beam = [(0.0, target_state, [])]
    #Best fidelity and corresponding sequence
    best_fid = env._compute_fidelity(init_state)
    best_seq = []
#beam serch
    def expand(beam, visited_all, other_all, is_backward=False):
        nonlocal best_fid, best_seq
        if not beam:
            return [], None
        #all states in beam are stacked in 1 batch
        obs_batch = np.stack([env.canonical_obs(st) for _, st, _ in beam], axis=0) 
        #VQC, no training
        with torch.no_grad():
            logits = actor(torch.from_numpy(obs_batch))
            log_probs = torch.log_softmax(logits, dim=-1).numpy()

        candidates = {}
        #multiply state by each action matrix and check for overlapping states
        for i, (_, st, seq) in enumerate(beam):
            prev_action = seq[-1] if seq else None
            next_states = env.gate_matrices @ st
            overlaps = np.abs(next_states @ st.conj())

            for action in range(len(env.actions)):
                #filter out useless actions
                if overlaps[action] >= 1.0 - 1e-6:
                    continue
                if prev_action is not None and action == env.inverse_of[prev_action]:
                    continue
                #append the computed state and sequence
                ns = next_states[action]
                new_seq = seq + [action]
                k = key_of(ns)
                #Check if it fits the target and return if thats the ase
                if not is_backward:
                    fid = env._compute_fidelity(ns)
                    if fid > best_fid + 1e-6 or (
                        abs(fid - best_fid) <= 1e-6 and len(new_seq) < len(best_seq)
                    ):
                        best_fid, best_seq = fid, new_seq
                    if fid >= 0.999:
                        return None, (new_seq, fid)

                # Meet-in-the-middle collision check
                if k in other_all:
                    if not is_backward:
                        bwd_seq = other_all[k][1]
                        full_seq = new_seq + [env.inverse_of[a] for a in reversed(bwd_seq)]
                    else:
                        fwd_seq = other_all[k][1]
                        full_seq = fwd_seq + [env.inverse_of[a] for a in reversed(new_seq)]

                    # Verify exact state fidelity
                    s_check = init_state.copy()
                    for a in full_seq:
                        s_check = env.gate_matrices[a] @ s_check
                    exact_fid = env._compute_fidelity(s_check)
                    if exact_fid >= 0.999:
                        return None, (full_seq, exact_fid)
                #Skip visited states
                if k in visited_all:
                    continue
                #Keep the highest scoring measure
                score = float(log_probs[i, action])
                if k not in candidates or score > candidates[k][0]:
                    candidates[k] = (score, ns, new_seq)
        #append new visited states
        for k, (_, ns, nseq) in candidates.items():
            visited_all[k] = (ns, nseq)
        #Get next beam - make it easier to pick right choices
        next_beam = sorted(candidates.values(), key=lambda x: x[0], reverse=True)[:beam_width]
        return next_beam, None
    #1 step forward and 1 step backward, if collision is after 12 steps it just returns the best state
    for _ in range(1, max_half_depth + 1):
        fwd_beam, hit = expand(fwd_beam, fwd_all, bwd_all, is_backward=False)
        if hit is not None:
            return hit[0], hit[1]

        bwd_beam, hit = expand(bwd_beam, bwd_all, fwd_all, is_backward=True)
        if hit is not None:
            return hit[0], hit[1]

    return best_seq, best_fid

#qubits for vqc specifically --- doesn't change anything for environment
def find_circuit(n_qubits, n_layers, episodes, target, max_steps=18, beam_width=256):
    # Environment creation
    env = QuantumCircuitEnv(target_state=target, max_steps=max_steps)
    n_actions = len(env.actions)

    # VQC setup & layers now live inside VQCActor; ClassicalCritic added for PPO
    actor = VQCActor(n_qubits, n_layers, n_actions)
    critic = ClassicalCritic(hidden_dim=64)

    #  PyTorch Optimizer with separate learning rates for quantum vs classical layers
    optimizer = optim.Adam(
        [
            {"params": [actor.weights], "lr": 0.003},
            {"params": actor.input_layer.parameters(), "lr": 0.01},
            {"params": actor.policy_head.parameters(), "lr": 0.01},
            {"params": critic.parameters(), "lr": 0.005},
        ]
    )

    # PPO hyperparameters — batching via rollout_episodes (16) and minibatch_size (64) so updates stay stable
    rollout_episodes = 16
    ppo_epochs = 4
    minibatch_size = 64
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.03
    vf_coef = 0.5

    # recording best sequence for plotting
    best_fidelity = -1.0
    best_sequence = []

    buf_states, buf_actions, buf_log_probs = [], [], []
    buf_masks, buf_returns, buf_advantages = [], [], []

    # training Loop
    for episode in range(episodes):
        obs, info = env.reset()
        mask = info["action_mask"]
        done = False
        episode_reward = 0.0

        ep_states, ep_actions, ep_log_probs = [], [], []
        ep_masks, ep_rewards, ep_values = [], [], []

        while not done:
            #  Turn np array into PyTorch tensor
            obs_t = torch.from_numpy(obs)
            mask_t = torch.from_numpy(mask)

            # Forward pass -> pick a gate (now with action mask, critic value, and no_grad)
            with torch.no_grad():
                dist = actor.get_dist(obs_t, mask_t)
                action_t = dist.sample()
                log_prob_t = dist.log_prob(action_t)
                value_t = critic(obs_t)

            #  Act on the environment (use .item() to convert tensor -> int)
            action = action_t.item()
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward

            # save for the 16-episode rollout buffer
            ep_states.append(obs)
            ep_actions.append(action)
            ep_log_probs.append(log_prob_t.item())
            ep_masks.append(mask)
            ep_rewards.append(reward)
            ep_values.append(value_t.item())

            obs = next_obs
            mask = info["action_mask"]

            if (info["fidelity"] > best_fidelity + 1e-6) or (
                abs(info["fidelity"] - best_fidelity) <= 1e-6
                and len(env.gate_sequence) < len(best_sequence)
            ):
                best_fidelity = info["fidelity"]
                best_sequence = env.gate_sequence.copy()

        # Bootstrap final state value if episode was truncated (not solved)
        if terminated:
            next_val = 0.0
        else:
            with torch.no_grad():
                next_val = critic(torch.from_numpy(obs)).item()

        # Compute GAE advantages, then returns
        # GAE - difference between expected reward and actual reward
        T = len(ep_rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            v_next = next_val if t == T - 1 else ep_values[t + 1]
            delta = ep_rewards[t] + gamma * v_next - ep_values[t]
            gae = delta + gamma * gae_lambda * gae
            advantages[t] = gae

        returns = advantages + np.array(ep_values, dtype=np.float32)

        buf_states.extend(ep_states)
        buf_actions.extend(ep_actions)
        buf_log_probs.extend(ep_log_probs)
        buf_masks.extend(ep_masks)
        buf_returns.extend(returns)
        buf_advantages.extend(advantages)

        if (episode + 1) % rollout_episodes == 0 or (episode + 1) == episodes:
            states_t = torch.tensor(np.array(buf_states), dtype=torch.float32)
            actions_t = torch.tensor(buf_actions, dtype=torch.long)
            old_log_probs_t = torch.tensor(buf_log_probs, dtype=torch.float32)
            masks_t = torch.tensor(np.array(buf_masks), dtype=torch.bool)
            returns_t = torch.tensor(np.array(buf_returns), dtype=torch.float32)
            adv_t = torch.tensor(np.array(buf_advantages), dtype=torch.float32)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            n_samples = len(buf_states)
            for _ in range(ppo_epochs):
                perm = torch.randperm(n_samples)
                for start in range(0, n_samples, minibatch_size):
                    idx = perm[start : start + minibatch_size]

                    dist = actor.get_dist(states_t[idx], masks_t[idx])
                    new_log_probs = dist.log_prob(actions_t[idx])
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_log_probs - old_log_probs_t[idx])

                    
                    # we optimize towards the lower bound - PPO - we don't want to overcommit to one lucky move from sampling
                    surr1 = ratio * adv_t[idx]
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
                    actor_loss = -torch.min(surr1, surr2).mean()

                    values_pred = critic(states_t[idx])
                    critic_loss = nn.functional.mse_loss(values_pred, returns_t[idx])

                    loss = actor_loss + vf_coef * critic_loss - ent_coef * entropy

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(actor.parameters()) + list(critic.parameters()), 0.5
                    )
                    optimizer.step()

            buf_states.clear()
            buf_actions.clear()
            buf_log_probs.clear()
            buf_masks.clear()
            buf_returns.clear()
            buf_advantages.clear()

        if (episode + 1) % 32 == 0 or info["fidelity"] >= 0.99:
            print(
                f"Episode {episode + 1:4d} | Fid: {info['fidelity']:.4f} | "
                f"Best: {best_fidelity:.4f} (len {len(best_sequence)}) | "
                f"Reward: {episode_reward:.2f}"
            )

    print(f"\nPPO Best Fidelity: {best_fidelity:.4f} (len {len(best_sequence)})")
    print("PPO Best Gate Sequence:", [env.actions[idx][0] for idx in best_sequence])

    # Run Bidirectional VQC-Guided Beam Search using the trained VQC Actor
    beam_seq, beam_fid = vqc_bidirectional_beam_search(
        actor, env, beam_width=beam_width, max_half_depth=6
    )
    print(f"\nVQC-Guided Bidirectional Beam Search Fidelity: {beam_fid:.4f} (len {len(beam_seq)})")
    print("Beam Gate Sequence:", [env.actions[idx][0] for idx in beam_seq])

    if (beam_fid > best_fidelity + 1e-6) or (
        abs(beam_fid - best_fidelity) <= 1e-6 and len(beam_seq) < len(best_sequence)
    ):
        best_fidelity, best_sequence = beam_fid, beam_seq

    return best_sequence, best_fidelity, env