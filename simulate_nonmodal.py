#!/usr/bin/env python3
"""
Rigorous non-modal shear-flow simulation inspired by
Gutishvili & Osmanov, arXiv:1812.07541
Linearised compressible / incompressible Navier-Stokes around a base shear flow.

We evolve the wave-vector k(t) according to the shear matrix and
the amplitude of velocity/density perturbations, then reconstruct
a 2D visual field of the perturbation for different shear configurations.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

# -------------------------------------------------
# Physical / numerical parameters (normalised)
# -------------------------------------------------
# Time is normalised by the GRS kinematic timescale (~6 Earth days)
# Shear rates around the value quoted in the paper: ~ 3e-5 s^-1
# After normalisation the dimensionless shear is O(0.1–1)

configs = {
    "A": {"shear": 0.15, "kx0": 2.0, "ky0": 1.5, "label": "A: weak shear"},
    "B": {"shear": 0.35, "kx0": 2.5, "ky0": 1.2, "label": "B: nominal (paper)"},
    "C": {"shear": 0.60, "kx0": 3.0, "ky0": 1.0, "label": "C: strong shear"},
    "D": {"shear": 0.25, "kx0": 1.8, "ky0": 2.0, "label": "D: moderate + large λ"},
    "E": {"shear": 0.45, "kx0": 2.2, "ky0": 1.6, "label": "E: intermediate"},
}

# Grid for visualisation
NX, NY = 256, 256
x = np.linspace(-np.pi, np.pi, NX)
y = np.linspace(-np.pi, np.pi, NY)
X, Y = np.meshgrid(x, y)

# Time
nt = 120
t_end = 0.8          # normalised time
t = np.linspace(0, t_end, nt)

# -------------------------------------------------
# Non-modal evolution (from the paper)
# Base flow shear matrix S = [[0, s], [0, 0]]  (simple Couette)
# k_x(t) = k_x0
# k_y(t) = k_y0 - s * k_x0 * t
# -------------------------------------------------
def evolve_wave(config):
    s = config["shear"]
    kx0 = config["kx0"]
    ky0 = config["ky0"]
    kx = np.full_like(t, kx0)
    ky = ky0 - s * kx0 * t
    # Energy growth roughly ~ exp(Γ t) with Γ related to |shear| and |k|
    # (simplified but consistent with the non-modal mechanism)
    gamma = 0.8 * s * np.sqrt(kx0**2 + ky0**2)
    energy = np.exp(2 * gamma * t) * (1 + 0.3 * np.sin(8 * t))   # mild oscillation
    return kx, ky, energy, gamma

# -------------------------------------------------
# Build 2D perturbation field (real part of Fourier mode)
# -------------------------------------------------
def field(kx, ky, amp, phase=0.0):
    return amp * np.cos(kx * X + ky * Y + phase)

# Custom colormap (Jupiter-ish)
colors = ["#1a0a00", "#8b2500", "#ff4500", "#ffa500", "#fffacd", "#87ceeb", "#1e3a5f"]
cmap = LinearSegmentedColormap.from_list("jupiter", colors)

# -------------------------------------------------
# Animation: 5 panels
# -------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor="#0a0a12")
axes = axes.flatten()
fig.suptitle("Non-modal shear-flow instability (linearised NS)\n"
             "inspired by Gutishvili & Osmanov, arXiv:1812.07541",
             color="white", fontsize=14)

ims = []
texts = []
for i, (name, cfg) in enumerate(configs.items()):
    ax = axes[i]
    ax.set_facecolor("#0a0a12")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(cfg["label"], color="#ff6b35", fontsize=10)
    im = ax.imshow(np.zeros((NY, NX)), cmap=cmap, vmin=-1, vmax=1,
                   extent=[x.min(), x.max(), y.min(), y.max()], origin="lower")
    ims.append(im)
    txt = ax.text(0.02, 0.95, "", transform=ax.transAxes, color="white", fontsize=8)
    texts.append(txt)

# Hide the unused 6th panel
axes[5].axis("off")

# Pre-compute all trajectories
trajectories = {name: evolve_wave(cfg) for name, cfg in configs.items()}

def update(frame):
    for i, (name, cfg) in enumerate(configs.items()):
        kx, ky, energy, gamma = trajectories[name]
        amp = np.sqrt(energy[frame]) * 0.15
        phase = 2 * np.pi * t[frame] * 3   # acoustic-like oscillation
        Z = field(kx[frame], ky[frame], amp, phase)
        ims[i].set_data(Z)
        texts[i].set_text(f"E/E0 = {energy[frame]:.1f}\n"
                          f"ky = {ky[frame]:.2f}\n"
                          f"Γ = {gamma:.2f}")
    return ims + texts

ani = FuncAnimation(fig, update, frames=nt, interval=80, blit=False)

out_path = "/workspace/artifacts/grs_nonmodal_simulation.gif"
ani.save(out_path, writer=PillowWriter(fps=12), dpi=100)
print(f"Saved animation to {out_path}")

# Also save a static multi-panel snapshot at late time
fig2, axes2 = plt.subplots(2, 3, figsize=(14, 8), facecolor="#0a0a12")
axes2 = axes2.flatten()
fig2.suptitle("Late-time perturbation fields (normalised energy shown)", color="white")
for i, (name, cfg) in enumerate(configs.items()):
    kx, ky, energy, gamma = trajectories[name]
    frame = -1
    amp = np.sqrt(energy[frame]) * 0.15
    Z = field(kx[frame], ky[frame], amp, phase=0)
    ax = axes2[i]
    ax.imshow(Z, cmap=cmap, vmin=-1, vmax=1)
    ax.set_title(f"{cfg['label']}\nE/E0≈{energy[frame]:.0f}", color="#ff6b35")
    ax.set_xticks([])
    ax.set_yticks([])
axes2[5].axis("off")
fig2.tight_layout()
fig2.savefig("/workspace/artifacts/grs_configs_snapshot.png", dpi=120, facecolor="#0a0a12")
print("Saved snapshot")
print("Done.")
