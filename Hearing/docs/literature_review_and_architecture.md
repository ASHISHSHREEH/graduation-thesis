# Literature Review and Block-Based DSP Architecture for Digital Hearing Aids

## 1. Motivation and System Constraints

Sensorineural hearing loss (SNHL) does not simply attenuate incoming sound uniformly; it reduces audibility of soft sounds while leaving discomfort thresholds largely unchanged—a phenomenon known as **loudness recruitment**—and degrades frequency selectivity and temporal resolution [1, 3]. Because of this compressed usable dynamic range, an effective digital hearing aid cannot act as a simple linear amplifier. Instead, it must reshape gain across both **frequency** and **signal level** while operating under tight real-time electroacoustic constraints:

- **Ultra-low end-to-end latency:** Delay between microphone pickup and receiver (speaker) playback must typically stay below **5–10 ms** (especially in open-fit devices) to avoid perceptible comb-filtering between direct acoustic leakage and amplified sound, as well as audio-visual desynchronization [1, 2].
- **Acoustic feedback stability:** Because the microphone and receiver sit within millimeters of each other, amplified sound leaks back through the ear canal vent or casing to the microphone, creating a closed-loop electroacoustic system prone to ringing and howling [2, 4].
- **Low power and fixed-point/embedded efficiency:** Wearable DSP hardware requires low algorithmic complexity and minimal memory footprint [2, 4].

---

## 2. Literature Review of Core Signal Processing Blocks

Drawing on the foundational hearing-aid signal processing literature [1–4], a modern digital hearing aid comprises four primary DSP stages plus optional scene-adaptive control.

### 2.1 Acoustic Feedback Modeling and Cancellation (`DFS` / `DFC` / `AFC`)

When output $y(n)$ feeds back through an acoustic feedback path $F(z)$ to the microphone, the microphone signal $m(n)$ becomes:

$$m(n) = x(n) + F(z)\,y(n)$$

where $x(n)$ is the desired near-end acoustic signal. With forward hearing-aid gain $G(z)$, the closed-loop transfer function is:

$$H_{\text{cl}}(z) = \frac{G(z)}{1 - G(z)F(z)}$$

By the **Barkhausen stability criterion**, sustained oscillation (howling) occurs at any frequency $\omega_0$ where both:
1. Loop gain magnitude reaches unity: $|G(e^{j\omega_0}) F(e^{j\omega_0})| \ge 1$, and
2. Loop phase is an integer multiple of $2\pi$: $\angle G(e^{j\omega_0}) + \angle F(e^{j\omega_0}) = 2\pi k$.

Approaches reviewed in Puder [2] and Strasser & Puder [4] include:
- **Feedback Suppression (`DFS`/`DFC`):** Gain reduction or adaptive notch filtering at detected howling frequencies. Simple and low-cost, but degrades sound quality (especially music) and only reacts *after* instability begins.
- **Adaptive Feedback Cancellation (`AFC`):** Uses an adaptive FIR filter $\hat{F}(z)$ (commonly NLMS or sub-band NLMS) in parallel with $F(z)$ to estimate the feedback contribution $\hat{f}(n)$ from the receiver signal $y(n)$ and subtract it from $m(n)$ before forward amplification:
  $$e(n) = m(n) - \hat{F}(z)\,y(n)$$
- **The Bias Problem and Sub-band Decorrelation:** As Strasser & Puder [4] highlight, because $y(n) = G(z)e(n)$ is directly derived from $x(n)$, $y(n)$ and $x(n)$ are correlated—especially for tonal signals like speech vowels or music. Standard NLMS therefore produces a biased estimate $\hat{F}(z) \neq F(z)$ and cancels part of the desired signal. Practical AFC systems mitigate this using:
  - **Decorrelation filters / phase modulation / delay** in the forward or adaptive update path,
  - **Sub-band AFC with non-parametric variable step-size (VSS)** control, which freezes or slows adaptation during strong near-end speech bursts and adapts rapidly when the physical feedback path changes (e.g., putting a phone to the ear) [4].

---

### 2.2 Noise Suppression / Reduction (`NR`)

Background noise severely reduces speech intelligibility for listeners with SNHL, even when audibility is restored [1, 2]. Puder [2] and Launer et al. [1] categorize NR into:
- **Single-channel spectral enhancement:** Operates on short-time Fourier transform (STFT) or filter-bank sub-bands. Tracks the noise power spectral density $P_{\text{noise}}(k, m)$ during speech pauses (via Voice Activity Detection or Minimum Statistics) and applies a real-valued spectral gain $G_{\text{NR}}(k, m) \in [G_{\min}, 1]$, such as **Spectral Subtraction**, **Wiener filtering**, or **MMSE-STSA** (Minimum Mean-Square Error Short-Time Spectral Amplitude estimation). Effective against stationary noise (fan, HVAC, traffic) with low latency if paired with an analysis/synthesis filter bank, though aggressive suppression introduces "musical noise" artifacts.
- **Multi-microphone spatial processing (Beamforming):** Uses two or more microphones (e.g., dual-mic directional/cardioid or adaptive MVDR/GSC beamformers) to preserve sound arriving from the front while attenuating off-axis noise [1, 2]. Beamforming improves SNR without single-channel spectral distortion, making it complementary to single-channel NR.

---

### 2.3 Dynamic Range Compression (`DRC`) and Automatic Gain Control (`AGC`)

Kates [3] provides the authoritative analysis of digital DRC architectures for hearing aids. Normal hearing spans roughly $0\text{–}120\text{ dB SPL}$, whereas an impaired ear may have elevated thresholds (e.g., $50\text{ dB SPL}$) with an unchanged uncomfortable loudness level ($100\text{–}110\text{ dB SPL}$). DRC maps the wide acoustic dynamic range into the listener's narrowed residual range:

- **Key Static Parameters (per band):**
  - **Compression Threshold / Kneepoint ($T_k$):** Input level (dB SPL or dBFS) above which compression engages.
  - **Compression Ratio ($CR$):** Slope of the input/output curve above $T_k$; e.g., $CR = 2:1$ means a $10\text{ dB}$ input increase yields a $5\text{ dB}$ output increase. Wide Dynamic Range Compression (**WDRC**) typically uses low kneepoints ($40\text{–}55\text{ dB SPL}$) and mild ratios ($1.5:1$ to $3:1$).
  - **Makeup Gain / Linear Gain ($G_0$):** Prescriptive amplification for soft inputs below $T_k$.
  - **Output Compression Limiting (`AGCo`):** High threshold ($85\text{–}105\text{ dB SPL}$) and high ratio ($CR \ge 10:1$) at the final output stage to prevent painful loudness spikes and DAC clipping [1, 3].
- **Key Dynamic Parameters:**
  - **Attack time ($\tau_a$):** How fast gain decreases when level jumps (typically $1\text{–}10\text{ ms}$ to protect against transients).
  - **Release time ($\tau_r$):** How fast gain recovers when level drops (fast syllabic release $40\text{–}100\text{ ms}$ vs. slow AGC $300\text{–}1000\text{ ms}$ to avoid "pumping" background noise) [3].
- **Filter-Bank Architectures (Kates [3]):**
  1. *Broadband DRC:* Single detector and gain; susceptible to low-frequency noise "blooming" and suppressing high-frequency consonants.
  2. *Multi-channel Filter Bank (e.g., 3–16 bands):* Independent level detection and compression per band; standard in clinical hearing aids.
  3. *FFT / STFT Compression:* High frequency resolution, but block size dictates latency.
  4. *Side-branch & Frequency-warped Filter Banks:* Separates the low-latency audio path from a frequency-warped (Bark/ERB-like) spectral analysis side branch, achieving auditory frequency resolution with minimal group delay [3].

---

### 2.4 Filtering and Equalization (Audiogram Fitting)

After or alongside WDRC, frequency-shaping equalization tailors overall spectral tilt to the user's audiogram using prescriptive rules such as **NAL-NL2** or **DSL v5** [1]:
- Typically implemented via a **crossover filter bank** (e.g., 4th-order Linkwitz-Riley crossovers ensuring flat summed magnitude response) feeding per-band gain/compression, followed by a **multiband parametric EQ** or **graphic/FIR equalizer** for fine-tuning insertion gain and compensating receiver transducer frequency response.

---

### 2.5 Advanced Extensions

1. **Environmental Classification & Parameter Adaptation:** Extracts frame-level acoustic features (spectral centroid, spectral flux, zero-crossing rate, modulation depth, SNR estimate) to classify the scene into states such as `speech_in_quiet`, `speech_in_noise`, `noise`, or `music` [1, 2]. When `music` is detected, NR is attenuated or bypassed and WDRC release times are lengthened to preserve musical dynamics; when `speech_in_noise` is detected, directional/NR aggressiveness and high-frequency emphasis increase.
2. **Real-Time Embedded Deployment:** Simulink models using fixed-size frame buffers and code-generation-ready blocks (`Audio Toolbox` / `DSP System Toolbox`) can target **Simulink Support Package for Raspberry Pi Hardware** or C/C++ code generation via **MATLAB Coder / Simulink Coder** for portable ARM/mobile prototyping [2].

---

## 3. Block-Based Simulink & Audio Toolbox Architecture

### 3.1 Stage 1: Baseline Input $\rightarrow$ Output with Acoustic Crosstalk Loop

Before adding signal processing, a closed-loop testbed is required to safely simulate microphone-to-speaker acoustic leakage inside Simulink/MATLAB without risking physical speaker/ear damage:

```text
                +-----------------------------------------------+
   x(n) ------> | (+)  Sum  ---> [ Forward Gain / Limiter ] --->|---> y(n) (Speaker / File)
                +---^-------------------------------------------+
                    |                                           |
                    |        +-----------------------------+    |
                    +--------| Gain * Delay * H_fb(z)      |<---+
                             |   (Acoustic Crosstalk F(z)) |
                             +-----------------------------+
```

- **Crosstalk model $F(z)$:** Modeled as a propagation delay $D$ (e.g., $1\text{–}5\text{ ms}$, or $16\text{–}80$ samples at $16\text{ kHz}$), a resonant bandpass/low-pass IIR filter $H_{\text{fb}}(z)$ representing ear-canal/enclosure acoustic coupling (commonly peaking around $2\text{–}4\text{ kHz}$), and an adjustable coupling attenuation $\alpha \in (0, 1)$.
- **Simulink Blocks:** `Audio Device Reader` / `From Multimedia File` $\rightarrow$ `Sum` $\rightarrow$ `Gain` $\rightarrow$ `Audio Device Writer` / `To Multimedia File`, with feedback branch `Delay` $\rightarrow$ `Discrete Filter` $\rightarrow$ `Gain`.

### 3.2 Stage 2: Full Hearing Aid Pipeline Architecture

```text
  m(n) = x(n) + F(z)y(n)
         |
         v
      +-----+     +--------------------+     +--------------------+     +--------------------+
 ---> | (+) |---->|  Noise Reduction   |---->|  Crossover Filter  |---->|   Multiband DRC    |
      +--^--+     | (Spectral / Wiener)|     | (Linkwitz-Riley)   |     | (Per-Band WDRC)    |
         |        +--------------------+     +--------------------+     +---------+----------+
         |                                                                        |
         |   f_hat(n)                                                             v
      +--+----------------+     +--------------------+     +--------------------+ |
      |   Adaptive Filter |<----|   Safety Limiter   |<----|   Multiband EQ     |<+
      | (NLMS / Sub-band) |     |      (AGCo)        |     | (Audiogram Shape)  |
      +-------------------+     +---------+----------+     +--------------------+
                                          |
                                          +---> y(n) ---> [ Acoustic Crosstalk F(z) ] ---> (to m(n))
```

### 3.3 Mapping to MathWorks Simulink & Audio Toolbox Components

| Hearing Aid Stage | MATLAB System Object (`Audio` / `DSP Toolbox`) | Simulink Block & Library | Purpose in Model |
| :--- | :--- | :--- | :--- |
| **Audio Input (Live / File)** | `audioDeviceReader` / `dsp.AudioFileReader` | `Audio Device Reader` / `From Multimedia File` (`Audio Toolbox` / `DSP System Toolbox`) | Stream microphone or `.wav` frames |
| **Audio Output (Live / File)** | `audioDeviceWriter` / `dsp.AudioFileWriter` | `Audio Device Writer` / `To Multimedia File` (`Audio Toolbox` / `DSP System Toolbox`) | Play to headset or save output |
| **Crosstalk Path $F(z)$** | `dsp.Delay` + `dsp.IIRFilter` | `Delay` + `Discrete Filter` + `Gain` (`Simulink`) | Simulate physical mic–speaker leakage |
| **Feedback Cancellation (`AFC`)** | `dsp.LMSFilter` (NLMS mode) | `LMS Filter` (`DSP System Toolbox / Adaptive Filters`) | Estimate & subtract $\hat{F}(z)y(n)$ |
| **Noise Reduction (`NR`)** | `dsp.STFT` + `dsp.ISTFT` + custom spectral gain | `STFT` / `ISTFT` + `MATLAB Function` block | Estimate noise PSD & apply Wiener/spectral gain |
| **Frequency Splitting** | `crossoverFilter` | `Crossover Filter` (`Audio Toolbox / Audio Processing Algorithm Design`) | Split signal into 3–4 flat-summed bands |
| **Multi-band DRC (`WDRC`)** | `compressor` (one per band) | `Compressor` (`Audio Toolbox / Dynamic Range Control`) | Restore soft speech audibility & compress loud peaks |
| **Equalization (`EQ`)** | `multibandParametricEQ` | `Multiband Parametric EQ` (`Audio Toolbox`) | Fit target audiogram insertion gain |
| **Output Limiter (`AGCo`)** | `limiter` | `Limiter` (`Audio Toolbox / Dynamic Range Control`) | Prevent clipping & uncomfortable loudness |

---

## 4. References

1. **Launer, S., Zakis, J. A., & Moore, B. C. J. (2016).** Hearing Aid Signal Processing. In G. R. Popelka, B. C. J. Moore, R. R. Fay, & A. N. Popper (Eds.), *Hearing Aids* (Springer Handbook of Auditory Research, Vol. 56, pp. 93–130). Springer. DOI: `10.1007/978-3-319-33036-5_4`.
2. **Puder, H. (2009).** Hearing aids: An overview of the state-of-the-art, challenges, and future trends of an interesting audio signal processing application. *2009 6th International Symposium on Image and Signal Processing and Analysis (ISPA)*, Salzburg, Austria, pp. 1–6. DOI: `10.1109/ISPA.2009.5297793`.
3. **Kates, J. M. (2005).** Principles of Digital Dynamic-Range Compression. *Trends in Amplification*, 9(2), 45–76. DOI: `10.1177/108471380500900202`.
4. **Strasser, F., & Puder, H. (2015).** Adaptive Feedback Cancellation for Realistic Hearing Aid Applications. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 23(12), 2322–2333. DOI: `10.1109/TASLP.2015.2479038`.
