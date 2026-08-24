"""
Stage 3 Visualization Script
=============================
Simulates the two-microphone ANC setup and produces:
  1. Console metrics for each signal.
  2. A 3-panel waveform plot: Clean Speech | Primary Mic | Reference Mic.
  3. Saves all 4 signals (speech, noise, primary, reference) as WAV files.

Usage (from project root):
    .\\backend\\.venv\\Scripts\\python.exe scripts\\test_anc_simulator.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.audio.simulator import SimulatorConfig, simulate_anc_signals, get_correlation, get_max_cross_correlation
from app.audio.processing import save_audio, calculate_rms, calculate_peak, get_duration

NOISE_TYPES = ["stationary", "vehicle", "helicopter", "siren", "impulsive"]
OUT_DIR = "data/simulated"
PLOT_DIR = "scripts"

def run_simulation(noise_type: str, snr_db: float = 0.0):
    print(f"\n{'='*55}")
    print(f"  Simulating: noise_type='{noise_type}' | SNR={snr_db} dB")
    print(f"{'='*55}")

    cfg = SimulatorConfig(
        sr=16000,
        duration=5.0,
        snr_db=snr_db,
        noise_type=noise_type,
        ref_delay_samples=10,
        ref_scale=0.85,
        ref_interference=0.02,
        random_seed=42,
    )
    sigs = simulate_anc_signals(cfg)

    # ------------------------------------------------------------------ metrics
    dur = get_duration(sigs.primary, sigs.sr)
    print(f"  Sample Rate : {sigs.sr} Hz")
    print(f"  Duration    : {dur:.2f} s")
    print(f"  Clean Speech — RMS: {calculate_rms(sigs.clean_speech):.4f} | Peak: {calculate_peak(sigs.clean_speech):.4f}")
    print(f"  Noise        — RMS: {calculate_rms(sigs.noise):.4f} | Peak: {calculate_peak(sigs.noise):.4f}")
    print(f"  Primary Mic  — RMS: {calculate_rms(sigs.primary):.4f} | Peak: {calculate_peak(sigs.primary):.4f}")
    print(f"  Reference Mic— RMS: {calculate_rms(sigs.reference):.4f} | Peak: {calculate_peak(sigs.reference):.4f}")

    d = cfg.ref_delay_samples
    corr_zero  = get_correlation(sigs.noise[d:], sigs.reference[d:])
    corr_lagged = get_max_cross_correlation(sigs.noise, sigs.reference, lag_max=50)
    status = '[CORRELATED]' if corr_lagged > 0.5 else '[WEAK]'
    print(f"  Pearson (zero-lag)  : {corr_zero:.4f}")
    print(f"  Peak cross-corr     : {corr_lagged:.4f}  {status}")

    # ------------------------------------------------------------------ save WAV
    os.makedirs(OUT_DIR, exist_ok=True)
    prefix = os.path.join(OUT_DIR, noise_type)
    save_audio(f"{prefix}_clean_speech.wav",  sigs.clean_speech, sigs.sr)
    save_audio(f"{prefix}_noise.wav",          sigs.noise,        sigs.sr)
    save_audio(f"{prefix}_primary_mic.wav",    sigs.primary,      sigs.sr)
    save_audio(f"{prefix}_reference_mic.wav",  sigs.reference,    sigs.sr)
    print(f"  Saved WAVs to: {OUT_DIR}/")

    # ------------------------------------------------------------------ plot
    t = np.linspace(0, dur, len(sigs.primary))
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    fig.suptitle(
        f"Two-Microphone ANC Simulation  |  Noise: {noise_type}  |  SNR={snr_db} dB",
        fontsize=13, fontweight="bold",
    )

    plots = [
        (sigs.clean_speech, "Clean Speech",    "#16a34a"),
        (sigs.primary,      "Primary Mic (Speech + Noise)", "#1d4ed8"),
        (sigs.reference,    "Reference Mic (Correlated Noise)", "#dc2626"),
    ]
    for ax, (sig, title, color) in zip(axes, plots):
        ax.plot(t, sig, color=color, linewidth=0.6, alpha=0.85)
        ax.set_ylabel("Amplitude", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="semibold")
        ax.grid(True, linestyle="--", alpha=0.4)
        rms = calculate_rms(sig)
        ax.annotate(f"RMS={rms:.4f}", xy=(0.98, 0.85), xycoords="axes fraction",
                    fontsize=8, ha="right",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    axes[-1].set_xlabel("Time (s)", fontsize=9)
    plt.tight_layout()

    plot_path = os.path.join(PLOT_DIR, f"anc_simulation_{noise_type}.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  Plot saved : {plot_path}")

    return sigs


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    for noise_type in NOISE_TYPES:
        run_simulation(noise_type, snr_db=0.0)
    print("\n\nAll simulations complete.")


if __name__ == "__main__":
    main()
