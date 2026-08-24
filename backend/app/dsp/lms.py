"""
LMS (Least Mean Squares) Adaptive Filter
==========================================
Standard time-domain adaptive filter for noise cancellation.

Two-microphone setup:
    d[n]  = primary mic  = speech[n] + noise[n]   (what we want to clean)
    x[n]  = reference mic = correlated noise       (noise estimate)

Algorithm (per sample n):
    1. Filter output (noise estimate):
       y[n] = w[n]^T · x_buf[n]
              where x_buf[n] = [x[n], x[n-1], ..., x[n-M+1]]  (tap-delay line)

    2. Error signal (enhanced speech estimate):
       e[n] = d[n] − y[n]

    3. Weight update (gradient descent on MSE):
       w[n+1] = w[n] + mu · e[n] · x_buf[n]

Convergence condition (sufficient but not necessary):
    0 < mu < 2 / (M · max_power_of_x)

The filter converges when it learns the transfer function H between the
noise source and the primary mic, so that y[n] ≈ noise component in d[n].
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class LMSResult:
    """All outputs from a single LMS run."""
    y: np.ndarray          # Estimated noise (filter output)
    e: np.ndarray          # Error / enhanced speech signal
    weights: np.ndarray    # Final filter coefficient vector  (length M)
    weight_norms: np.ndarray  # ||w[n]|| over time  (convergence curve)
    mse_curve: np.ndarray  # Instantaneous squared error e[n]^2 (learning curve)
    snr_before: float      # SNR of primary signal vs clean speech
    snr_after: float       # SNR of error signal vs clean speech
    config: "LMSConfig"


@dataclass
class LMSConfig:
    """Configuration for the LMS adaptive filter."""
    M: int = 64           # Filter length (number of taps)
    mu: float = 0.01      # Step size / learning rate
    clip_weights: float = 10.0  # Max absolute weight value (0 = disabled)


def _snr_db(signal: np.ndarray, reference: np.ndarray) -> float:
    """
    Compute SNR in dB between a noisy/enhanced signal and a clean reference.
    SNR = 10·log10(P_signal / P_noise_residual)
    where P_noise_residual = mean((signal - reference)^2).
    """
    n = min(len(signal), len(reference))
    diff = signal[:n] - reference[:n]
    sig_power = np.mean(reference[:n] ** 2)
    noise_power = np.mean(diff ** 2)
    if noise_power == 0:
        return float("inf")
    if sig_power == 0:
        return float("-inf")
    return float(10.0 * np.log10(sig_power / noise_power))


def lms_filter(
    d: np.ndarray,
    x: np.ndarray,
    config: LMSConfig | None = None,
    clean_speech: np.ndarray | None = None,
) -> LMSResult:
    """
    Run the LMS adaptive noise canceller.

    Parameters
    ----------
    d : np.ndarray
        Primary microphone signal (speech + correlated noise).
    x : np.ndarray
        Reference microphone signal (correlated noise only).
    config : LMSConfig, optional
        Algorithm hyper-parameters. Defaults to LMSConfig().
    clean_speech : np.ndarray, optional
        Ground-truth clean speech for SNR calculation only.
        If None, SNR values are set to NaN.

    Returns
    -------
    LMSResult
        Dataclass containing y, e, weights, weight_norms, mse_curve,
        snr_before, snr_after, config.
    """
    if config is None:
        config = LMSConfig()

    M = config.M
    mu = float(config.mu)

    # ------------------------------------------------------------------ Align
    N = min(len(d), len(x))
    d = d[:N].astype(np.float64)   # float64 for numerical stability in weight update
    x = x[:N].astype(np.float64)

    # ------------------------------------------------------------------ Init
    w = np.zeros(M, dtype=np.float64)   # filter weights
    y = np.zeros(N, dtype=np.float64)   # filter output (noise estimate)
    e = np.zeros(N, dtype=np.float64)   # error / enhanced speech
    weight_norms = np.zeros(N, dtype=np.float32)
    mse_curve = np.zeros(N, dtype=np.float32)

    # Tap-delay line (circular buffer replaced by np.roll – clear for readability)
    x_buf = np.zeros(M, dtype=np.float64)

    # ------------------------------------------------------------------ Main loop
    for n in range(N):
        # Shift tap-delay line: newest sample at index 0
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x[n]

        # --- Step 1: compute filter output (noise estimate) ---
        y[n] = w @ x_buf

        # --- Step 2: error signal (speech estimate) ---
        e[n] = d[n] - y[n]

        # --- Step 3: weight update ---
        w += mu * e[n] * x_buf

        # Optional weight clipping for stability with large signals/steps
        if config.clip_weights > 0:
            np.clip(w, -config.clip_weights, config.clip_weights, out=w)

        # Record diagnostics
        weight_norms[n] = float(np.linalg.norm(w))
        mse_curve[n] = float(e[n] ** 2)

    # ------------------------------------------------------------------ SNR
    if clean_speech is not None:
        snr_before = _snr_db(d.astype(np.float32), clean_speech)
        snr_after = _snr_db(e.astype(np.float32), clean_speech)
    else:
        snr_before = float("nan")
        snr_after = float("nan")

    return LMSResult(
        y=y.astype(np.float32),
        e=e.astype(np.float32),
        weights=w.astype(np.float32),
        weight_norms=weight_norms,
        mse_curve=mse_curve,
        snr_before=snr_before,
        snr_after=snr_after,
        config=config,
    )
