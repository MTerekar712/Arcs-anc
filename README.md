# Intelligent ANC System for Defence Communication

An AI/ML-enabled Adaptive Noise Cancellation (ANC) software prototype designed for suppressing stationary, non-stationary, and impulsive defence-related noise (e.g., helicopter hums, gunfire, engine rumble) while preserving speech intelligibility.

This is a **software-only prototype** that simulates the primary microphone (speech + noise) and reference microphone (noise only) signals using audio files.

---

## Project Structure

```
SIH/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI application entrypoint
│   │   ├── api/
│   │   │   └── router.py          # API route definitions (processing, status)
│   │   ├── dsp/
│   │   │   ├── adaptive_filters.py # Core LMS, NLMS algorithms
│   │   │   └── preprocessing.py   # Signal simulation and audio loading
│   │   └── ai/
│   │       └── classifier.py      # Noise classification models (lightweight CNN)
│   ├── tests/
│   │   └── test_dsp.py            # Unit tests verifying filter convergence
│   ├── requirements.txt           # Python backend dependencies
│   └── run.py                     # Script to start the FastAPI server
├── frontend/                      # React + Vite web dashboard
│   ├── src/
│   │   ├── components/            # Dashboard modules, audio playback, metrics
│   │   └── App.jsx                # Web application shell
│   └── package.json               # Frontend dependencies
├── data/
│   ├── clean/                     # Clean speech WAV files
│   └── noise/                     # Defence-related noise WAV files
└── README.md                      # This file
```

---

## Quickstart Guide

### 1. Backend Setup & Run

The backend is built with FastAPI and runs on Python 3.10+.

```bash
# Navigate to backend directory
cd backend

# Create virtual environment (if not already done)
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the FastAPI server
python run.py
```
The backend API documentation will be available at: http://127.0.0.1:8000/docs

### 2. Frontend Setup & Run

The frontend is a Vite + React web application.

```bash
# Navigate to frontend directory
cd frontend

# Install package dependencies
npm install

# Start the Vite development server
npm run dev
```
The frontend application will be hosted at: http://localhost:5173

---

## Generating Synthetic Audio for Simulation

If you do not have external speech and noise audio files, run the synthetic audio generator to initialize sample files:

```bash
python backend/generate_synthetic_data.py
```
This generates:
* `data/clean/synthetic_speech.wav` (clean vocal harmonics)
* `data/noise/helicopter.wav` (low-frequency rotor hum + white noise)
* `data/noise/gunfire.wav` (periodic high-amplitude impulsive shots)

---

## Verification & Testing

To run DSP and algorithm convergence unit tests:

```bash
cd backend
.venv\Scripts\pytest
```
