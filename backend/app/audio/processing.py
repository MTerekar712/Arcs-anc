import numpy as np
import librosa
import soundfile as sf

def load_audio(file_path: str, sr: int | None = 16000, mono: bool = True) -> tuple[np.ndarray, int]:
    """
    Load a WAV audio file.
    
    Parameters:
    file_path (str): Path to the WAV file.
    sr (int | None): Configurable target sample rate. If None, uses original.
    mono (bool): Convert multi-channel signal to mono.
    
    Returns:
    data (np.ndarray): Audio time series (float32).
    actual_sr (int): Sample rate of the loaded audio.
    """
    data, actual_sr = librosa.load(file_path, sr=sr, mono=mono)
    return data, actual_sr

def save_audio(file_path: str, data: np.ndarray, sr: int) -> None:
    """Save processed float32 audio as a WAV file."""
    sf.write(file_path, data, sr)

def normalize_amplitude(data: np.ndarray) -> np.ndarray:
    """Normalize amplitude peak to range [-1.0, 1.0]."""
    peak = np.max(np.abs(data))
    if peak > 0:
        return data / peak
    return data

def get_duration(data: np.ndarray, sr: int) -> float:
    """Calculate the duration of the audio in seconds."""
    if sr <= 0:
        raise ValueError("Sample rate must be greater than zero.")
    return len(data) / sr

def calculate_rms(data: np.ndarray) -> float:
    """Calculate the Root Mean Square (RMS) amplitude of the audio signal."""
    if len(data) == 0:
        return 0.0
    return float(np.sqrt(np.mean(data ** 2)))

def calculate_peak(data: np.ndarray) -> float:
    """Calculate the peak absolute amplitude of the audio signal."""
    if len(data) == 0:
        return 0.0
    return float(np.max(np.abs(data)))

def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """
    Calculate the Signal-to-Noise Ratio (SNR) in dB.
    
    SNR = 10 * log10(P_signal / P_noise)
    
    Parameters:
    signal (np.ndarray): Pure speech/signal array.
    noise (np.ndarray): Pure noise array.
    
    Returns:
    snr_db (float): The SNR ratio in decibels.
    """
    min_len = min(len(signal), len(noise))
    if min_len == 0:
        raise ValueError("Audio arrays cannot be empty.")
        
    s = signal[:min_len]
    v = noise[:min_len]
    
    sig_power = np.mean(s ** 2)
    noise_power = np.mean(v ** 2)
    
    if noise_power == 0:
        return float('inf')
    if sig_power == 0:
        return float('-inf')
        
    return float(10 * np.log10(sig_power / noise_power))
