# Embedded C99 & Raspberry Pi Deployment Target

Zero-heap-allocation C99 implementation of the hearing aid DSP kernel (`VSS-NLMS AFC` + `Scene Classifier` + `4-band LR4 Crossover` + `Per-band WDRC` + `Audiogram EQ` + `10 Hz SSB frequency shifter` + `AGCo Limiter`) designed for:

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

## Sample rates and the AFC

`ha_init()` returns `0` on success and `-1` for an unsupported rate. Supported rates are 16000, 22050, 32000, 44100 and 48000 Hz: the frequency shifter's all-pass phase-splitter coefficients are tabulated per rate in `hearing_aid_core.c`, and they must match `_SHIFTER_COEFFS` in `python/hearing_aid_dsp.py`.

The feedback canceller is plain VSS-NLMS (step 0.002, 9 ms of taps, no pre-whitening). Stability against closed-loop bias comes from the 10 Hz single-sideband shift placed just before the limiter, which decorrelates the loudspeaker signal from the incoming speech. `ha_set_frequency_shift(st, hz)` changes the shift, and `st->shift_enabled = 0` bypasses it. `st->afc_clamp_events` counts how often the weight-norm safety clamp fired; it should stay at 0. The evidence for these defaults is in `python/afc_benchmark.py`. Spectral noise reduction exists only in the Python reference.

Frames longer than `HA_MAX_FRAME_SIZE` (128) are truncated by `ha_process_frame`. The WAV harness expects 16-bit mono PCM.

