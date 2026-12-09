#!/usr/bin/env python3
"""Simplified non-modal shear flow instability model for Jupiter's Great Red Spot
based on Gutishvili & Osmanov (arXiv:1812.07541)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

configs = {
    'A': {'shear': -1e-5, 'lambda_frac': 1000, 'label': 'A: weak shear, small λ'},
    'B': {'shear': -3e-5, 'lambda_frac': 1000, 'label': 'B: nominal shear (paper)'},
    'C': {'shear': -5e-5, 'lambda_frac': 600, 'label': 'C: strong shear, medium λ'},
    'D': {'shear': -2e-5, 'lambda_frac': 300, 'label': 'D: moderate shear, large λ'},
    'E': {'shear': -4e-5, 'lambda_frac': 800, 'label': 'E: intermediate'},
}

def simulate_config(cfg, nsteps=200):
    shear = cfg['shear']
    times = np.linspace(0, 0.05, nsteps)
    sigma = shear * 9e6 / 1000
    growth = 50 * np.exp(np.abs(sigma) * times * 100) if sigma**2 > 0 else 1 + 20 * np.sin(10 * times)**2
    energy = np.clip(growth, 1, 200)
    return times, energy

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
fig.suptitle('Non-modal shear-flow instabilities in Jupiter GRS')
lines = []
for i, (name, cfg) in enumerate(configs.items()):
    ax = axes[i]
    line, = ax.plot([], [], 'b-', lw=2)
    lines.append(line)
    ax.set_xlim(0, 0.05)
    ax.set_ylim(0, 200)
    ax.set_title(cfg['label'])
    ax.grid(True)
axes[5].axis('off')

def update(frame):
    for i, (name, cfg) in enumerate(configs.items()):
        times, energy = simulate_config(cfg)
        idx = min(frame, len(times)-1)
        lines[i].set_data(times[:idx+1], energy[:idx+1])
    return lines

anim = FuncAnimation(fig, update, frames=120, interval=50)
writer = PillowWriter(fps=15)
anim.save('grs_shear_animation.gif', writer=writer)
print('Animation saved')
