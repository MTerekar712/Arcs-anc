"""
Two-Microphone ANC Simulator
=============================
Simulates the physical microphone arrangement used in Adaptive Noise Cancellation:

    Primary mic:   d[n] = speech[n] + noise[n]
    Reference mic: x[n] = H(noise[n], delay, scale) + small_interference[n]

The reference signal is correlated with the noise component in the primary
signal. This correlation is the prerequisite for adaptive ANC to function.

All signals are float32, normalised to [-1.0, 1.0].
"""

import numpy as np
from scipy import signal as scipy_signal
from dataclasses import dataclass
from typing import Literal

NoiseType = Literal[
    "stationary",
    "vehicle",
    "helicopter",
    "siren",
    "impulsive",
]


@dataclass
class SimulatorConfig:
    """Configuration for the two-microphone ANC simulator."""
    sr: int = 16000                # Sample rate (Hz)
    duration: float = 5.0         # Signal duration (seconds)
    snr_db: float = 0.0           # Target SNR (dB) at primary mic
    noise_type: NoiseType = "helicopter"  # Type of synthetic noise
    ref_delay_samples: int = 10   # Reference mic propagation delay (samples)
    ref_scale: float = 0.85       # Reference mic coupling gain (<1 = some loss)
    ref_interference: float = 0.02  # Tiny uncorrelated noise in reference mic
    speech_f0: float = 120.0      # Fundamental speech frequency (Hz)
    random_seed: int | None = 42  # Reproducibility seed


@dataclass
class SimulatedSignals:
    """Container for all output signals from the simulator."""
    clean_speech: np.ndarray
    noise: np.ndarray
    primary: np.ndarray    # = clean_speech + scaled_noise
    reference: np.ndarray  # = correlated noise estimate at reference mic
    sr: int
    config: SimulatorConfig


# ---------------------------------------------------------------------------
# Internal noise generators
# ---------------------------------------------------------------------------

def _make_stationary_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """White Gaussian noise – maximum stationarity."""
    return rng.standard_normal(n_samples).astype(np.float32)


def _make_vehicle_noise(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Engine-like noise: pink noise + harmonic series at engine idle (~80 Hz)."""
    t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)
    # Generate pink-ish noise by filtering white noise
    white = rng.standard_normal(n_samples).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    pink = scipy_signal.lfilter(b, a, white).astype(np.float32)

    # Engine harmonics (80, 160, 240 Hz)
    harmonics = (
        0.6 * np.sin(2 * np.pi * 80 * t)
        + 0.3 * np.sin(2 * np.pi * 160 * t)
        + 0.15 * np.sin(2 * np.pi * 240 * t)
    )
    return (0.6 * pink + 0.4 * harmonics).astype(np.float32)


def _make_helicopter_noise(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Helicopter rotor chop: low-frequency periodic + broadband turbulence."""
    t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)
    bpf = 25.0  # blade-pass frequency (Hz)
    rotor = (
        np.sin(2 * np.pi * bpf * t)
        + 0.4 * np.sin(2 * np.pi * 2 * bpf * t)
        + 0.2 * np.sin(2 * np.pi * 3 * bpf * t)
    )
    chop_env = 0.5 * (1.0 + np.sin(2 * np.pi * bpf * t - np.pi / 2)) ** 3
    turbulence = 0.25 * rng.standard_normal(n_samples).astype(np.float32)
    return ((rotor * chop_env).astype(np.float32) + turbulence)


def _make_siren_noise(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Frequency-sweeping siren: 700 Hz – 1200 Hz sweep at 2 Hz."""
    t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)
    sweep_rate = 2.0  # sweeps per second
    f_min, f_max = 700.0, 1200.0
    f_inst = f_min + (f_max - f_min) * 0.5 * (1.0 + np.sin(2 * np.pi * sweep_rate * t))
    phase = 2 * np.pi * np.cumsum(f_inst) / sr
    siren = np.sin(phase).astype(np.float32)
    # Add small broadband layer
    siren += 0.1 * rng.standard_normal(n_samples).astype(np.float32)
    return siren


def _make_impulsive_noise(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Periodic high-amplitude impulses (gunfire-like) with exponential decay."""
    noise = 0.05 * rng.standard_normal(n_samples).astype(np.float32)  # ambient floor
    n_shots = int(n_samples / sr * 5)  # ~5 shots/second
    shot_indices = rng.integers(0, n_samples - int(0.15 * sr), size=n_shots)
    decay_len = int(0.15 * sr)
    blast_t = np.linspace(0, 0.15, decay_len, endpoint=False)
    envelope = np.exp(-20 * blast_t).astype(np.float32)
    for idx in shot_indices:
        end = idx + decay_len
        if end <= n_samples:
            noise[idx:end] += rng.standard_normal(decay_len).astype(np.float32) * envelope
    return noise


def _generate_noise(config: SimulatorConfig, rng: np.random.Generator) -> np.ndarray:
    """Dispatch to the appropriate noise generator."""
    n = int(config.sr * config.duration)
    generators = {
        "stationary":  lambda: _make_stationary_noise(n, rng),
        "vehicle":     lambda: _make_vehicle_noise(n, config.sr, rng),
        "helicopter":  lambda: _make_helicopter_noise(n, config.sr, rng),
        "siren":       lambda: _make_siren_noise(n, config.sr, rng),
        "impulsive":   lambda: _make_impulsive_noise(n, config.sr, rng),
    }
    raw = generators[config.noise_type]()
    # Normalise to unit peak before SNR scaling
    peak = np.max(np.abs(raw))
    if peak > 0:
        raw /= peak
    return raw.astype(np.float32)


# ---------------------------------------------------------------------------
# Speech generator
# ---------------------------------------------------------------------------

def _generate_speech(config: SimulatorConfig) -> np.ndarray:
    """Voiced, amplitude-modulated harmonic signal to mimic clean speech."""
    n = int(config.sr * config.duration)
    t = np.linspace(0, config.duration, n, endpoint=False, dtype=np.float32)
    f0 = config.speech_f0
    s = (
        np.sin(2 * np.pi * f0 * t)
        + 0.50 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 3 * f0 * t)
        + 0.10 * np.sin(2 * np.pi * 4 * f0 * t)
    ).astype(np.float32)
    # Syllable-like amplitude modulation
    envelope = (
        0.5 * (1 + np.sin(2 * np.pi * 0.8 * t))
        * (0.5 * (1 + np.cos(2 * np.pi * 0.3 * t)))
    ).astype(np.float32)
    s *= envelope
    peak = np.max(np.abs(s))
    if peak > 0:
        s /= peak
    return s


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_anc_signals(config: SimulatorConfig | None = None) -> SimulatedSignals:
    """
    Simulate primary and reference microphone signals for a 2-mic ANC setup.

    Returns a SimulatedSignals dataclass with:
      - clean_speech   : normalised speech-only signal
      - noise          : raw noise source (unit peak)
      - primary        : d[n] = speech[n] + scaled_noise[n]  (MIC 1)
      - reference      : x[n] = H{noise}[n] + interference   (MIC 2)
      - sr             : sample rate used
      - config         : the SimulatorConfig used
    """
    if config is None:
        config = SimulatorConfig()

    rng = np.random.default_rng(config.random_seed)

    speech = _generate_speech(config)
    noise = _generate_noise(config, rng)

    # ------------------------------------------------------------------
    # SNR-based noise scaling
    # ------------------------------------------------------------------
    speech_power = np.mean(speech ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power > 0:
        target_noise_power = speech_power / (10 ** (config.snr_db / 10))
        noise_scale = np.sqrt(target_noise_power / noise_power)
    else:
        noise_scale = 1.0

    scaled_noise = (noise * noise_scale).astype(np.float32)

    # Primary microphone: MIC 1
    primary = (speech + scaled_noise).astype(np.float32)

    # ------------------------------------------------------------------
    # Reference microphone: MIC 2
    # Simulates the noise traveling through a different acoustic path.
    # y = scale * delay(noise) + small_uncorrelated_interference
    # ------------------------------------------------------------------
    # Simple acoustic path: low-pass filter + delay
    b_lp = np.array([0.3, 0.4, 0.3], dtype=np.float32)
    filtered_noise = scipy_signal.lfilter(b_lp, [1.0], scaled_noise).astype(np.float32)

    # Delay the filtered noise (propagation path difference)
    reference = np.roll(filtered_noise, config.ref_delay_samples) * config.ref_scale
    reference[:config.ref_delay_samples] = 0.0  # zero-pad start

    # Small uncorrelated interference (microphone self-noise, EMI etc.)
    interference = (
        config.ref_interference
        * rng.standard_normal(len(reference)).astype(np.float32)
    )
    reference = (reference + interference).astype(np.float32)

    return SimulatedSignals(
        clean_speech=speech,
        noise=scaled_noise,
        primary=primary,
        reference=reference,
        sr=config.sr,
        config=config,
    )


def get_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """
    Zero-lag Pearson correlation coefficient. Useful for periodic/tonal signals
    but near-zero for white or impulsive noise due to random sign.
    For a lag-aware measure use get_max_cross_correlation.
    """
    if len(a) != len(b):
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    a_z = a - np.mean(a)
    b_z = b - np.mean(b)
    denom = np.std(a_z) * np.std(b_z)
    if denom == 0:
        return 0.0
    return float(np.dot(a_z, b_z) / (len(a_z) * denom))


def get_max_cross_correlation(a: np.ndarray, b: np.ndarray,
                              lag_max: int = 50) -> float:
    """
    Return the peak absolute normalized cross-correlation between `a` and `b`
    over lags in [-lag_max, +lag_max].

    This is the physically correct measure for ANC validation: the reference
    mic sees the same noise as the primary mic but with a propagation delay.
    Even white and impulsive noise are strongly cross-correlated at the right
    lag — which is exactly what the adaptive filter exploits.

    Returns a value in [0, 1]; values > 0.5 indicate meaningful correlation.
    """
    n = min(len(a), len(b))
    a, b = a[:n].copy(), b[:n].copy()

    # Zero-mean and unit-variance normalisation
    for arr in (a, b):
        std = np.std(arr)
        if std > 0:
            arr -= np.mean(arr)
            arr /= std

    # Full cross-correlation, then slice the central ±lag_max window
    xcorr = np.correlate(a, b, mode="full")
    center = len(xcorr) // 2
    window = xcorr[center - lag_max: center + lag_max + 1]

    # Normalise by the zero-lag autocorrelation product
    norm = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if norm == 0:
        return 0.0
    return float(np.max(np.abs(window)) / norm)
