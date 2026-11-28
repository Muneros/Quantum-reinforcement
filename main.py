
import matplotlib.pyplot as plt
import pennylane as qml
from src.ai_project.train import find_circuit
import numpy as np

w = np.exp(1j * np.pi / 8)

target_state = np.array([
    1 + w,
    -1j + w,
    1 - w,
    -1j - w
], dtype=complex) / (2 * np.sqrt(2))
best_sequence,best_fidelity,env=find_circuit(4,4,10000,target_state)
fig, ax = qml.draw_mpl(env.circuit)(best_sequence)
ax.set_title(f"Best Circuit (Fidelity: {best_fidelity:.4f})")
plt.show()