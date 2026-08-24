import numpy as np
import pytest
from app.dsp.adaptive_filters import nlms_filter

def test_nlms_convergence():
    """Verify that the NLMS filter converges on a simple noise-cancelling task."""
    # Parameters
    sr = 16000
    duration = 1.0  # seconds
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # 1. Clean Speech (a simple 400Hz tone)
    s = np.sin(2 * np.pi * 400 * t)
    
    # 2. Noise source (a 1000Hz tone)
    v = np.sin(2 * np.pi * 1000 * t)
    
    # 3. Primary signal d(n) = s(n) + v(n)
    d = s + v
    
    # 4. Reference signal x(n) = v(n) (exactly same noise for simplicity)
    x = v
    
    # Filter settings
    M = 32      # Order
    mu = 0.5    # Step size
    
    # Run NLMS
    y, e, w = nlms_filter(x, d, M, mu)
    
    # Calculate power of signals after convergence (ignore first 2000 samples for startup transient)
    initial_noisy_power = np.mean(d[2000:]**2)
    cleaned_error_power = np.mean(e[2000:]**2)
    clean_speech_power = np.mean(s[2000:]**2)
    
    # Check if cleaned signal power is close to the original clean speech power
    # and significantly less than the noisy primary signal power.
    assert cleaned_error_power < initial_noisy_power, "Noise was not reduced."
    
    # The error e(n) should match clean speech s(n) closely.
    # Check that the MSE is small.
    mse = np.mean((e[2000:] - s[2000:])**2)
    assert mse < 0.05, f"NLMS failed to converge. MSE = {mse}"
