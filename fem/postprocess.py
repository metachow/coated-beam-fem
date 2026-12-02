"""Plotting helpers used by verification.py (figures written to ./results)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


def ensure_results_dir():
    os.makedirs('results', exist_ok=True)


def plot_tip_displacement(t, w_fem, w_analytical=None, filename='tip_displacement.png'):
    ensure_results_dir()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, w_fem * 1e3, 'b-', label='FEM', linewidth=0.8)
    if w_analytical is not None:
        ax.plot(t, w_analytical * 1e3, 'r--', label='Analytical', linewidth=0.8)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Tip displacement [mm]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'results/{filename}', dpi=150)
    plt.close(fig)


def plot_energy(t, KE, PE, filename='energy.png'):
    ensure_results_dir()
    fig, ax = plt.subplots(figsize=(10, 5))
    TE = KE + PE
    ax.plot(t, KE, label='Kinetic')
    ax.plot(t, PE, label='Potential')
    ax.plot(t, TE, 'k-', label='Total', linewidth=1.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Energy [J]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'results/{filename}', dpi=150)
    plt.close(fig)
