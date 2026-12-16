# VQC-PPO Quantum Circuit Synthesis (2-Qubit)

A hybrid quantum circuit synthesis project for 2-qubit quantum states that pairs a **Variational Quantum Circuit (VQC) Proximal Policy Optimization (PPO)** actor-critic agent with **bidirectional meet-in-the-middle beam search**.

## Overview

Given a target 2-qubit quantum state $|\psi_{\text{target}}\rangle$, the synthesizer searches for a gate sequence starting from $|00\rangle$ that reaches high state fidelity ($\text{fidelity} \ge 0.99$) within a bounded step budget.

Key components in the pipeline:
* **2-Qubit Gate Environment:** Precomputes `(14, 4, 4)` unitary gate matrices for fast matrix-vector state evolution, applies global-phase canonicalization, and prunes redundant/no-op moves (such as near-identity overlaps and immediate inverse gates).
* **VQC Policy (PPO):** Uses a parameterized quantum circuit actor and critic trained with PPO to propose gates toward the target state.
* **Bidirectional Beam Search Fallback:** Combines forward and backward expansion around the target state to find gate sequences when direct rollouts need extra search depth.

## Gate Set & Environment Defaults

* **Qubits:** 2 (`|00>` initial state)
* **Action Space (14 discrete gates):** Single- and two-qubit operations including `H`, `X`, `T`, `T†`, `P(±π/8)`, and `CNOT` across the 2-qubit register
* **Max Episode Steps:** `18`
* **Target Fidelity Threshold:** `0.99`

## Project Structure

* `main.py` — Entry point running circuit synthesis (`find_circuit`) for a target state.
* `train.py` — PPO training loop and VQC actor-critic logic.
* `pyproject.toml` — Project dependencies and Python configuration.

## Setup & Usage

Install dependencies using your preferred environment manager (e.g., `uv` or `pip`) based on `pyproject.toml`:

```bash
uv sync

