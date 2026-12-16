# Simulink & Audio Toolbox Hearing Aid Simulation

An open-source, block-based hearing aid signal processing testbed designed for **MATLAB / Simulink (Audio Toolbox)** with a runnable **Python (`numpy` / `scipy`) DSP mirror** for offline validation when MATLAB is not available locally.

## Project Structure

```text
Hearing/
├── README.md
├── watchdog.py                                 # One-command runner connecting all steps & checks
├── docs/
│   └── literature_review_and_architecture.md   # Literature review & block architecture
├── embedded/
│   ├── CMakeLists.txt                          # CMake build for static C99 core + ALSA/WAV targets
│   ├── Makefile                                # Direct GCC/Raspberry Pi OS build rules
│   ├── README.md                               # Raspberry Pi & offline C99 build guide
│   ├── hearing_aid_core.h                      # Zero-malloc C99 hearing-aid DSP kernel header
│   ├── hearing_aid_core.c                      # C99 AFC + LR4 + WDRC + EQ + Limiter + Scene Classifier
│   ├── raspi_alsa_main.c                       # Real-time ALSA full-duplex Raspberry Pi host
│   └── wav_harness_main.c                      # Portable offline 16-bit PCM WAV harness
├── matlab/
│   ├── step1_baseline_crosstalk.m              # MATLAB System-object baseline + crosstalk loop
│   ├── build_baseline_simulink_model.m         # Programmatic Step 1 Simulink (.slx) builder
│   ├── step2_hearing_aid_pipeline.m            # MATLAB Audio Toolbox full Step 2 DSP pipeline
│   ├── build_hearing_aid_simulink_model.m      # Programmatic Step 2 Simulink (.slx) builder
│   ├── step3_scene_adaptive_pipeline.m         # Step 3 scene-adaptive MATLAB Audio Toolbox script
│   └── deploy_raspberry_pi_codegen.m           # MATLAB Coder C generation & Raspberry Pi target setup
├── python/
│   ├── baseline_crosstalk.py                   # Runnable Python mirror of Step 1 crosstalk loop
│   ├── hearing_aid_dsp.py                      # Step 2 DSP blocks (AFC, freq. shifter, NR, LR4, WDRC, EQ, Limiter)
│   ├── afc_benchmark.py                        # AFC usable-gain ablation, determinism & shifter checks
│   ├── hearing_aid_pipeline.py                 # Runnable Python mirror of full Step 2 pipeline
│   ├── scene_classifier.py                     # Acoustic scene classifier + DCTC + VATA MLC gate
│   ├── step3_adaptive_scene_pipeline.py        # Runnable Step 3 scene-adaptive closed-loop simulation
│   ├── bandit_fitting.py                       # LinUCB contextual bandit self-fitting preset adapter
│   ├── step4_evaluation_harness.py             # Speech-in-noise, SNHL simulator & STFT/SNR plots
│   └── realtime_headset.py                     # Live `sounddevice` headset streaming (fixed/adaptive)
└── outputs/                                    # Generated test audio & metrics (created at runtime)
```

## Quick Start

### 1. Python Verification (Runs Locally Without MATLAB)
Requires Python 3.11+ (`watchdog.py` auto-installs `numpy` and `scipy` if missing):

```powershell
# Run everything and automatically open the two-level visual dashboard (figures + audio players)
python watchdog.py

# Re-open the visual dashboard immediately from existing outputs/ without re-running simulations
python watchdog.py --serve-only

# Headless / CI mode (saves outputs/visual_dashboard.html & PNGs without starting a local server)
python watchdog.py --no-serve

# Or run individual steps directly:
python python/baseline_crosstalk.py
python python/hearing_aid_pipeline.py
python python/step3_adaptive_scene_pipeline.py
python python/step4_evaluation_harness.py
python python/bandit_fitting.py
python python/realtime_headset.py --mode adaptive   # requires: pip install sounddevice
```

By default, all scripts load the Japanese five-vowel recording [audio/Tokyo University of Information Sciences 3.m4a](audio/Tokyo%20University%20of%20Information%20Sciences%203.m4a) (`あ・い・う・え・お`, decoded automatically via `imageio-ffmpeg`, falling back to `../all/data/ABA/wav/arctic_a0001.wav` if absent), run stability/denoising/compression/classification scenarios, print telemetry metrics, and write processed `.wav` files, `.png` plots, `visual_dashboard.html`, and `.json` metrics to `outputs/`.

### 2. MATLAB & Simulink (Run in MATLAB / MATLAB Online)
1. Open MATLAB and change directory to `Hearing/matlab`.
2. **Step 1 Baseline:** Run `step1_baseline_crosstalk` (or `build_baseline_simulink_model` to generate `hearing_aid_baseline.slx`).
3. **Step 2 Full Hearing Aid Pipeline:** Run `step2_hearing_aid_pipeline` (supports `'file'` and `'realtime'` modes using `dsp.LMSFilter`, `crossoverFilter`, `compressor`, `multibandParametricEQ`, and `limiter`), or run `build_hearing_aid_simulink_model` to programmatically generate and open `hearing_aid_step2.slx` in Simulink.
4. **Step 3 Scene Adaptation & Deployment:** Run `step3_scene_adaptive_pipeline` for real-time environment classification and parameter adaptation, or run `deploy_raspberry_pi_codegen('all')` to generate static-memory C code via MATLAB Coder and configure `hearing_aid_step2.slx` for Raspberry Pi.

### 3. Embedded C99 / Raspberry Pi Deployment
See [embedded/README.md](embedded/README.md) for building the zero-allocation C99 DSP kernel (`hearing_aid_core.c`) with ALSA full-duplex audio on Raspberry Pi OS (`make raspi`) or the offline WAV harness (`make wav_test`).

## Roadmap

- [x] Literature review & block-based DSP architecture specification (`docs/literature_review_and_architecture.md`)
- [x] Step 1: Input $\rightarrow$ Output baseline with delayed & filtered acoustic crosstalk feedback (MATLAB, Simulink builder, Python mirror)
- [x] Step 2: Core Hearing Aid DSP blocks (Noise Reduction, Multi-band DRC/AGC, Equalization, Adaptive Feedback Cancellation)
- [x] Advanced Extensions: Environment classification (`speech` / `music` / `noise`) and embedded deployment (Raspberry Pi / code generation)
