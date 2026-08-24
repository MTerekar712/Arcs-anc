import os
import numpy as np
import scipy.io.wavfile as wav

def generate_speech(sr=16000, duration=5.0):
    """Generate a clean voice-like harmonic signal with amplitude modulation."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Fundamental frequency F0 (male speaker ~120Hz)
    f0 = 120
    # Create speech harmonics
    speech = np.sin(2 * np.pi * f0 * t)
    speech += 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
    speech += 0.25 * np.sin(2 * np.pi * 3 * f0 * t)
    speech += 0.1 * np.sin(2 * np.pi * 4 * f0 * t)
    
    # Apply a low-frequency envelope to simulate syllables/words
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 0.8 * t)) * (0.5 * (1 + np.cos(2 * np.pi * 0.3 * t)))
    speech = speech * envelope
    
    # Normalize to 16-bit range
    speech = speech / np.max(np.abs(speech))
    return (speech * 32767).astype(np.int16)

def generate_helicopter_noise(sr=16000, duration=5.0):
    """Generate helicopter noise (low-frequency rotor chop + white noise background)."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Low-frequency rotor hum (blade pass frequency ~25Hz)
    rotor = np.sin(2 * np.pi * 25 * t) + 0.3 * np.sin(2 * np.pi * 50 * t)
    # Chop envelope (sharp pulses)
    chop = 0.5 * (1 + np.sin(2 * np.pi * 25 * t - np.pi/2))**4
    
    # Engine engine hum (120Hz)
    engine = 0.4 * np.sin(2 * np.pi * 120 * t)
    
    # Broad-band turbulent noise
    turbulent_noise = np.random.normal(0, 0.2, len(t))
    
    noise = (rotor * chop) + engine + turbulent_noise
    noise = noise / np.max(np.abs(noise))
    return (noise * 32767).astype(np.int16)

def generate_gunfire_noise(sr=16000, duration=5.0):
    """Generate periodic high-amplitude impulses simulating automatic gunfire."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    noise = np.zeros_like(t)
    
    # Fire 5 shots during 5 seconds
    shot_times = [1.0, 1.8, 2.6, 3.4, 4.2]
    
    for shot in shot_times:
        idx = int(shot * sr)
        # Blast decay curve: e^(-alpha * t) * white noise
        decay_len = int(0.3 * sr)  # 300ms decay
        if idx + decay_len < len(t):
            blast_t = np.linspace(0, 0.3, decay_len, endpoint=False)
            envelope = np.exp(-15 * blast_t)
            blast = np.random.normal(0, 1.0, decay_len) * envelope
            noise[idx:idx+decay_len] += blast
            
    # Add light ambient white noise
    noise += np.random.normal(0, 0.02, len(t))
    
    # Normalize
    noise = noise / np.max(np.abs(noise))
    return (noise * 32767).astype(np.int16)

def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("data/noise", exist_ok=True)
    
    sr = 16000
    
    # Generate clean speech
    speech_data = generate_speech(sr=sr)
    wav.write("data/clean/synthetic_speech.wav", sr, speech_data)
    print("Created: data/clean/synthetic_speech.wav")
    
    # Generate noises
    heli_data = generate_helicopter_noise(sr=sr)
    wav.write("data/noise/helicopter.wav", sr, heli_data)
    print("Created: data/noise/helicopter.wav")
    
    gunfire_data = generate_gunfire_noise(sr=sr)
    wav.write("data/noise/gunfire.wav", sr, gunfire_data)
    print("Created: data/noise/gunfire.wav")

if __name__ == "__main__":
    main()
