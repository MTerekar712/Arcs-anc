import os
import sys
import numpy as np
import matplotlib
# Use Agg backend for matplotlib to avoid GUI requirements in headless environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add backend directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.audio.processing import (
    load_audio,
    save_audio,
    normalize_amplitude,
    calculate_rms,
    calculate_peak,
    get_duration
)

def ensure_synthetic_data():
    """Ensure that the synthetic voice data exists under data/clean/."""
    target_path = "data/clean/synthetic_speech.wav"
    if not os.path.exists(target_path):
        print(f"{target_path} not found. Generating synthetic speech...")
        from generate_synthetic_data import main as generate_main
        # Change cwd temporarily to run generator
        old_cwd = os.getcwd()
        os.chdir(os.path.join(os.path.dirname(__file__), "..", "backend"))
        try:
            generate_main()
        finally:
            os.chdir(old_cwd)

def main():
    # Make sure scripts and data dirs exist
    os.makedirs("scripts", exist_ok=True)
    ensure_synthetic_data()
    
    input_path = "data/clean/synthetic_speech.wav"
    output_path = "data/clean/processed_synthetic_speech.wav"
    plot_path = "scripts/waveform_plot.png"
    
    print(f"--- Loading audio file: {input_path} ---")
    data, sr = load_audio(input_path, sr=16000)
    
    # Calculate original parameters
    duration = get_duration(data, sr)
    rms_val = calculate_rms(data)
    peak_val = calculate_peak(data)
    
    print(f"Sample Rate: {sr} Hz")
    print(f"Duration:    {duration:.2f} seconds")
    print(f"Original RMS:  {rms_val:.4f}")
    print(f"Original Peak: {peak_val:.4f}")
    
    # Normalize amplitude
    print("\nNormalizing audio amplitude to [-1.0, 1.0]...")
    normalized_data = normalize_amplitude(data)
    
    norm_rms = calculate_rms(normalized_data)
    norm_peak = calculate_peak(normalized_data)
    print(f"Normalized RMS:  {norm_rms:.4f}")
    print(f"Normalized Peak: {norm_peak:.4f}")
    
    # Save processed audio
    print(f"Saving processed audio to: {output_path}")
    save_audio(output_path, normalized_data, sr)
    
    # Plot waveform
    print(f"Plotting waveform and saving to: {plot_path}")
    t = np.linspace(0, duration, len(normalized_data))
    
    plt.figure(figsize=(10, 4))
    plt.plot(t, normalized_data, color='#1e3a8a', alpha=0.8, label='Normalized Speech')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.title("Speech Signal Waveform - Preprocessing Stage")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized Amplitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    print("Pipeline test executed successfully.")

if __name__ == "__main__":
    main()
