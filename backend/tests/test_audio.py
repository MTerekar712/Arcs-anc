import os
import numpy as np
import pytest
from app.audio.processing import (
    normalize_amplitude,
    calculate_rms,
    calculate_peak,
    calculate_snr,
    get_duration,
    save_audio,
    load_audio
)

def test_rms_and_peak():
    """Verify that RMS and peak calculation match analytical values."""
    # Create a simple DC signal of 1s at value 0.5
    data = np.full(16000, 0.5)
    
    assert calculate_peak(data) == 0.5
    assert calculate_rms(data) == 0.5
    
    # Create a sine wave with amplitude 1.0 (Peak=1.0, RMS=1/sqrt(2) ~ 0.7071)
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    sine = np.sin(2 * np.pi * 100 * t)
    
    assert pytest.approx(calculate_peak(sine), rel=1e-3) == 1.0
    assert pytest.approx(calculate_rms(sine), rel=1e-3) == 0.7071

def test_normalization():
    """Verify that amplitude normalization scales peak to 1.0."""
    data = np.array([0.1, -0.5, 0.2, 0.4])
    normalized = normalize_amplitude(data)
    
    assert calculate_peak(normalized) == 1.0
    assert normalized[1] == -1.0  # -0.5 is scaled to -1.0
    assert normalized[0] == 0.2   # 0.1 is scaled to 0.2
    
    # Check all-zeros array
    zeros = np.zeros(10)
    assert np.array_equal(normalize_amplitude(zeros), zeros)

def test_duration():
    """Verify duration calculation."""
    data = np.zeros(32000)
    assert get_duration(data, 16000) == 2.0
    
    with pytest.raises(ValueError):
        get_duration(data, 0)

def test_snr_calculation():
    """Verify SNR calculation with known power ratios."""
    # Signal power = 1.0 (since mean of sine square is 0.5, let's scale it)
    # Let's make constant signals for precise control
    sig = np.full(100, 2.0)    # Power = 4.0
    noise = np.full(100, 1.0)  # Power = 1.0
    
    # SNR = 10 * log10(4 / 1) = 10 * 0.60206 = 6.0206 dB
    assert pytest.approx(calculate_snr(sig, noise), rel=1e-3) == 6.0206
    
    # Edge cases
    assert calculate_snr(sig, np.zeros(100)) == float('inf')
    assert calculate_snr(np.zeros(100), noise) == float('-inf')

def test_save_and_load(tmp_path):
    """Verify WAV save and reload fidelity."""
    file_path = os.path.join(tmp_path, "test.wav")
    sr = 16000
    
    # Simple sine wave
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    sig = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    
    # Save file
    save_audio(file_path, sig, sr)
    assert os.path.exists(file_path)
    
    # Load file
    loaded_sig, loaded_sr = load_audio(file_path, sr=sr)
    
    assert loaded_sr == sr
    # Check that loaded length is approximately equal and values are close
    assert len(loaded_sig) == len(sig)
    # librosa/soundfile loading has minor float deviations, verify high similarity
    assert pytest.approx(loaded_sig, abs=1e-3) == sig
