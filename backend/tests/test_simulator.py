"""
Unit tests for the two-microphone ANC simulator.
Verify that:
  - All noise types generate valid signals.
  - Reference signal is meaningfully correlated with the primary noise component.
  - Signal lengths match configured duration.
  - Primary = speech + noise (power check).
"""
import numpy as np
import pytest
from app.audio.simulator import (
    SimulatorConfig,
    simulate_anc_signals,
    get_correlation,
    get_max_cross_correlation,
    NoiseType,
)

ALL_NOISE_TYPES: list[NoiseType] = [
    "stationary", "vehicle", "helicopter", "siren", "impulsive"
]


@pytest.mark.parametrize("noise_type", ALL_NOISE_TYPES)
def test_signal_lengths(noise_type):
    """All output signals must have the correct length for every noise type."""
    cfg = SimulatorConfig(sr=16000, duration=2.0, noise_type=noise_type, random_seed=0)
    sigs = simulate_anc_signals(cfg)
    expected_len = int(cfg.sr * cfg.duration)

    assert len(sigs.clean_speech) == expected_len
    assert len(sigs.noise) == expected_len
    assert len(sigs.primary) == expected_len
    assert len(sigs.reference) == expected_len


@pytest.mark.parametrize("noise_type", ALL_NOISE_TYPES)
def test_reference_correlated_with_noise(noise_type):
    """
    The reference mic signal must be correlated with the primary-mic noise
    component over some lag offset.

    We use get_max_cross_correlation (peak over ±50 samples lag window)
    because the acoustic path introduces a small delay.  Even white and
    impulsive noise must have |peak_xcorr| > 0.5 since the reference is
    simply a delayed+filtered copy of the scaled noise.
    """
    cfg = SimulatorConfig(sr=16000, duration=3.0, noise_type=noise_type,
                          snr_db=0.0, random_seed=1)
    sigs = simulate_anc_signals(cfg)

    # Use lag-aware cross-correlation (correct for ANC validation)
    xcorr = get_max_cross_correlation(sigs.noise, sigs.reference, lag_max=50)
    assert xcorr > 0.5, (
        f"noise_type='{noise_type}': peak_xcorr={xcorr:.3f} < 0.5 — "
        f"reference not sufficiently correlated with primary noise."
    )


def test_primary_equals_speech_plus_noise():
    """primary[n] must equal clean_speech[n] + noise[n] element-wise."""
    cfg = SimulatorConfig(sr=16000, duration=1.0, snr_db=5.0, random_seed=42)
    sigs = simulate_anc_signals(cfg)

    expected = sigs.clean_speech + sigs.noise
    np.testing.assert_allclose(sigs.primary, expected, atol=1e-6,
                               err_msg="Primary signal ≠ speech + noise")


def test_snr_approximately_correct():
    """
    When SNR=10 dB the resulting primary-mic SNR should be within ±2 dB.
    """
    target_snr = 10.0
    cfg = SimulatorConfig(sr=16000, duration=3.0, snr_db=target_snr, random_seed=7)
    sigs = simulate_anc_signals(cfg)

    sig_power  = np.mean(sigs.clean_speech ** 2)
    noise_power = np.mean(sigs.noise ** 2)
    if noise_power > 0:
        actual_snr = 10 * np.log10(sig_power / noise_power)
    else:
        actual_snr = float('inf')

    assert abs(actual_snr - target_snr) < 2.0, (
        f"Expected SNR≈{target_snr} dB, got {actual_snr:.2f} dB"
    )


def test_reproducibility():
    """Same seed must produce identical signals."""
    cfg = SimulatorConfig(sr=16000, duration=1.0, random_seed=99)
    s1 = simulate_anc_signals(cfg)
    s2 = simulate_anc_signals(cfg)
    np.testing.assert_array_equal(s1.primary, s2.primary)
    np.testing.assert_array_equal(s1.reference, s2.reference)
