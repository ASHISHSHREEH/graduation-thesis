# Embedded C99 & Raspberry Pi Deployment Target

Zero-heap-allocation C99 implementation of the hearing aid DSP kernel (`PEM-VSS-NLMS AFC` + `Scene Classifier` + `4-band LR4 Crossover` + `Per-band WDRC` + `Audiogram EQ` + `AGCo Limiter`) designed for:

1. **Direct C99 Build on Raspberry Pi OS (ALSA Real-Time Audio):**
   ```bash
   sudo apt update && sudo apt install -y build-essential libasound2-dev
   cd Hearing/embedded
   make raspi
   # Example with USB audio interface on card 1 (32-sample / 2 ms frames at 16 kHz)
   ./hearing_aid_raspi plughw:1,0 plughw:1,0 16000
   ```
2. **Offline Portable WAV Test Harness (Linux / macOS / MinGW):**
   ```bash
   make wav_test
   ./hearing_aid_wav_test input_16k_mono.wav output_16k_mono.wav
   ```
3. **MATLAB Coder & Simulink Support Package for Raspberry Pi:**
   From MATLAB (`Hearing/matlab`), run `deploy_raspberry_pi_codegen` to generate static-memory C code via `codegen` or configure `hearing_aid_step2.slx` for the `Raspberry Pi` hardware target.
