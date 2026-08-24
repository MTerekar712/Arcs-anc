import numpy as np
import librosa
from scipy import signal

def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """Load an audio file and resample to target sample rate (default 16kHz)."""
    y, _ = librosa.load(path, sr=sr)
    return y

def normalize_signal(s: np.ndarray) -> np.ndarray:
    """Normalize signal amplitude to range [-1.0, 1.0]."""
    max_val = np.max(np.abs(s))
    if max_val > 0:
        return s / max_val
    return s

def simulate_mic_signals(speech: np.ndarray, noise: np.ndarray, snr_db: float = 0.0):
    """
    Simulate primary and reference microphone signals.
    
    Primary mic d(n) receives speech + noise.
    Reference mic x(n) receives noise through an acoustic coupling path.
    
    Parameters:
    speech (np.ndarray): Clean speech signal.
    noise (np.ndarray): Pure noise source signal.
    snr_db (float): Target Signal-to-Noise Ratio (SNR) in dB for primary mic.
    
    Returns:
    d (np.ndarray): Primary microphone signal (speech + noise).
    x (np.ndarray): Reference microphone signal (filtered/leaked noise).
    """
    # Match lengths
    min_len = min(len(speech), len(noise))
    s = speech[:min_len]
    v = noise[:min_len]
    
    # Normalize clean speech
    s = normalize_signal(s)
    
    # Calculate energy of speech and noise
    speech_power = np.mean(s**2)
    noise_power = np.mean(v**2)
    
    if noise_power == 0:
        raise ValueError("Noise signal has zero energy.")
        
    # Scale noise to meet the target SNR
    target_noise_power = speech_power / (10**(snr_db / 10))
    v_scaled = v * np.sqrt(target_noise_power / noise_power)
    
    # Primary microphone signal: d(n) = s(n) + v(n)
    d = s + v_scaled
    
    # Reference microphone signal: x(n) = H{v(n)} (e.g. simulated acoustic path with delay and dampening)
    # Simple lowpass filter and 10-sample delay to simulate spatial difference
    b = [0.8, 0.4, 0.2]
    a = [1.0, -0.2]
    v_filtered = signal.lfilter(b, a, v_scaled)
    x = np.roll(v_filtered, 10)  # Delay of 10 samples
    x[:10] = 0.0                 # Zero padding
    
    return d, x
