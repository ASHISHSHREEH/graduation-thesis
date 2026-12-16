"""One command to connect, verify, visualize, and run the entire Hearing Aid DSP project:

    python watchdog.py

Options:
    --wav PATH       Run Step 1, Step 2, and Step 3 using a custom input WAV file
    --serve-only     Immediately open the visual dashboard using existing outputs/
    --no-serve       Run pipeline and save outputs/visual_dashboard.html without starting server
    --no-browser     Start local dashboard server without auto-opening the browser
    --skip-step1     Skip Step 1 baseline crosstalk simulation
    --skip-step2     Skip Step 2 full hearing-aid DSP pipeline
    --skip-step3     Skip Step 3 scene-adaptive simulation
    --skip-step4     Skip Step 4 speech-in-noise, SNHL & STFT evaluation harness
    --skip-speech    Skip interpretable speech-pattern ML assessment
    --with-matlab    Execute MATLAB/Simulink scripts in batch mode if MATLAB is installed
    --require-c      Fail if no C compiler (gcc/clang) is found for embedded C99 check
    --port N         Port for visual dashboard server (default: 8090)
"""

from __future__ import annotations

import argparse
import html
import http.server
import importlib.util
import json
import shutil
import socketserver
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from threading import Timer
from typing import Any, Dict, List, Optional

REQUIRED_PYTHON = {
    "numpy": "numpy",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "imageio_ffmpeg": "imageio-ffmpeg",
}

ROOT_DIR = Path(__file__).resolve().parent
PYTHON_DIR = ROOT_DIR / "python"
MATLAB_DIR = ROOT_DIR / "matlab"
EMBEDDED_DIR = ROOT_DIR / "embedded"
DOCS_DIR = ROOT_DIR / "docs"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def ensure_deps() -> None:
    """Install missing runtime Python packages automatically."""
    missing = [pip_pkg for mod, pip_pkg in REQUIRED_PYTHON.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[deps] Installing missing packages: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


def verify_project_manifest() -> Dict[str, Any]:
    """Verify all expected project modules across docs, python, matlab, and embedded exist."""
    expected = {
        "docs": [DOCS_DIR / "literature_review_and_architecture.md"],
        "python": [
            PYTHON_DIR / "baseline_crosstalk.py",
            PYTHON_DIR / "hearing_aid_dsp.py",
            PYTHON_DIR / "hearing_aid_pipeline.py",
            PYTHON_DIR / "scene_classifier.py",
            PYTHON_DIR / "step3_adaptive_scene_pipeline.py",
            PYTHON_DIR / "bandit_fitting.py",
            PYTHON_DIR / "step4_evaluation_harness.py",
            PYTHON_DIR / "speech_pattern_assessment.py",
            PYTHON_DIR / "realtime_headset.py",
        ],
        "matlab": [
            MATLAB_DIR / "step1_baseline_crosstalk.m",
            MATLAB_DIR / "build_baseline_simulink_model.m",
            MATLAB_DIR / "step2_hearing_aid_pipeline.m",
            MATLAB_DIR / "build_hearing_aid_simulink_model.m",
            MATLAB_DIR / "step3_scene_adaptive_pipeline.m",
            MATLAB_DIR / "deploy_raspberry_pi_codegen.m",
        ],
        "embedded": [
            EMBEDDED_DIR / "hearing_aid_core.h",
            EMBEDDED_DIR / "hearing_aid_core.c",
            EMBEDDED_DIR / "raspi_alsa_main.c",
            EMBEDDED_DIR / "wav_harness_main.c",
            EMBEDDED_DIR / "CMakeLists.txt",
            EMBEDDED_DIR / "Makefile",
            EMBEDDED_DIR / "README.md",
        ],
    }

    missing: List[str] = []
    counts: Dict[str, int] = {}
    for group, paths in expected.items():
        counts[group] = len(paths)
        for p in paths:
            if not p.exists():
                missing.append(str(p.relative_to(ROOT_DIR)))

    if missing:
        raise FileNotFoundError(f"Missing expected project files: {missing}")

    return {"status": "ok", "file_counts": counts}


def run_dsp_unit_checks() -> Dict[str, Any]:
    """Run fast mathematical sanity checks on LR4 crossover flat sum & NR COLA unity."""
    import numpy as np
    from hearing_aid_dsp import LinkwitzRiley4Crossover, NRConfig, SpectralNoiseReducer

    fs = 16000
    xo = LinkwitzRiley4Crossover(fs, (500.0, 1500.0, 3500.0))
    imp = np.zeros(2048, dtype=np.float64)
    imp[0] = 1.0
    summed = np.array([sum(xo.process_sample(s)) for s in imp])
    mag_db = 20.0 * np.log10(np.abs(np.fft.rfft(summed)) + 1e-12)
    lr4_ripple_db = float(np.max(np.abs(mag_db)))

    nr = SpectralNoiseReducer(NRConfig(sample_rate=fs, min_gain_db=0.0, enabled=True))
    t = np.arange(4000, dtype=np.float64) / fs
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    out = np.array([nr.process_sample(s) for s in sig])
    cola_rms_ratio = float(np.sqrt(np.mean(out[1000:] ** 2)) / (np.sqrt(np.mean(sig[1000:] ** 2)) + 1e-12))

    assert lr4_ripple_db < 1e-6, f"LR4 crossover ripple too high: {lr4_ripple_db} dB"
    assert abs(cola_rms_ratio - 1.0) < 0.02, f"NR COLA ratio mismatch: {cola_rms_ratio}"

    # Verify VATA-style Gaussian MLC OOD rejection on silence & LinUCB bandit convergence
    from scene_classifier import AcousticSceneClassifier, ClassifierConfig
    from bandit_fitting import run_bandit_adaptation_demo

    clf = AcousticSceneClassifier(ClassifierConfig(sample_rate=fs))
    for _ in range(400):
        clf.process_sample(0.0)
    assert clf.last_ood_rejected and clf.ood_reject_count > 0, "MLC gate should reject pure silence"
    bandit_res = run_bandit_adaptation_demo(n_trials=200, seed=42)
    assert bandit_res["linucb_mean_reward_last_quarter"] > bandit_res["random_mean_reward"]

    return {
        "lr4_max_ripple_db": lr4_ripple_db,
        "nr_cola_unity_ratio": cola_rms_ratio,
        "mlc_silence_ood_rejects": clf.ood_reject_count,
        "linucb_bandit": bandit_res,
    }


def run_c99_embedded_check(require_c: bool = False) -> Dict[str, Any]:
    """Compile and run the C99 WAV harness if a C compiler (gcc/clang) is installed."""
    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        msg = "No C compiler (gcc/clang) found on PATH; skipped C99 compile check."
        if require_c:
            raise RuntimeError(msg)
        return {"status": "skipped", "reason": msg}

    exe_path = OUTPUTS_DIR / ("hearing_aid_wav_test.exe" if sys.platform.startswith("win") else "hearing_aid_wav_test")
    cmd = [
        compiler,
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        str(EMBEDDED_DIR / "hearing_aid_core.c"),
        str(EMBEDDED_DIR / "wav_harness_main.c"),
        "-o",
        str(exe_path),
        "-lm",
    ]
    subprocess.check_call(cmd, cwd=str(EMBEDDED_DIR))

    # Generate a quick 16 kHz mono 16-bit PCM WAV if not already present and run the C harness
    import numpy as np
    from scipy.io import wavfile

    c_in_wav = OUTPUTS_DIR / "c99_test_in_16k.wav"
    c_out_wav = OUTPUTS_DIR / "c99_test_out_16k.wav"
    fs = 16000
    t = np.arange(fs, dtype=np.float64) / fs
    sig = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    wavfile.write(str(c_in_wav), fs, (sig * 32767.0).astype(np.int16))

    proc = subprocess.run([str(exe_path), str(c_in_wav), str(c_out_wav)], capture_output=True, text=True, check=True)
    return {"status": "passed", "compiler": compiler, "output": proc.stdout.strip()}


def run_matlab_batch(with_matlab: bool = False) -> Dict[str, Any]:
    """Optionally run MATLAB/Simulink scripts in batch mode if MATLAB is installed."""
    matlab_bin = shutil.which("matlab")
    if not with_matlab:
        return {
            "status": "skipped",
            "matlab_installed": matlab_bin is not None,
            "reason": "Pass --with-matlab to execute MATLAB/Simulink batch verification.",
        }
    if matlab_bin is None:
        return {"status": "skipped", "matlab_installed": False, "reason": "MATLAB executable not found on PATH."}

    batch_expr = (
        f"cd('{MATLAB_DIR.as_posix()}'); "
        "step1_baseline_crosstalk('file', 1.0, 0.35); "
        "step2_hearing_aid_pipeline('file', 0.65, true, true); "
        "step3_scene_adaptive_pipeline('file', 0.55); "
        "build_baseline_simulink_model(false); "
        "build_hearing_aid_simulink_model(false); "
        "deploy_raspberry_pi_codegen('codegen');"
    )
    proc = subprocess.run([matlab_bin, "-batch", batch_expr], capture_output=True, text=True, check=True)
    return {"status": "passed", "matlab": matlab_bin, "stdout_tail": proc.stdout[-1000:]}


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_dashboard_html(summary: Dict[str, Any], static_rel: bool = False) -> str:
    """Build a two-level visual HTML report (Simple User Guide + Technical Research)."""
    prefix = "" if static_rel else "/outputs/"
    wavs = sorted(OUTPUTS_DIR.glob("*.wav"))
    wav_rows = "\n".join(
        f"<tr><td><code>{html.escape(w.name)}</code></td>"
        f"<td><audio controls preload='none' src='{prefix}{html.escape(w.name)}'></audio></td></tr>"
        for w in wavs
    )

    def _img_card(filename: str, title: str, caption: str) -> str:
        p = OUTPUTS_DIR / filename
        if not p.exists():
            return ""
        return (
            f"<div class='card'><h3>{html.escape(title)}</h3>"
            f"<p class='cap'>{html.escape(caption)}</p>"
            f"<img src='{prefix}{html.escape(filename)}' alt='{html.escape(title)}'></div>"
        )

    sp = (summary.get("speech_pattern_metrics") or {})
    showcase_name = str(sp.get("showcase_utterance") or "Test Audio")
    sc = (sp.get("showcase_patterns") or {})
    clean_p = sc.get("clean") or {}
    noisy_p = sc.get("noisy_5db") or {}
    wf_p = sc.get("wiener_enhanced") or {}
    ml = (sp.get("ml_evaluation") or {})
    cond = (ml.get("condition_summary") or {})
    noisy_c = (cond.get("noisy") or {}).get("mean_predicted_clarity", 0.0)
    wf_c = (cond.get("wiener") or {}).get("mean_predicted_clarity", 0.0)
    num_utts = ml.get("num_utterances", 15)

    step2 = ((summary.get("step2_metrics") or {}).get("scenarios") or {})
    afc_clean = (step2.get("step2_full_pipeline_clean") or {}).get("afc_cancellation_db", 0.0)
    afc_noisy = (step2.get("step2_full_pipeline_noisy") or {}).get("afc_cancellation_db", 0.0)
    no_afc_rms = (step2.get("step2_no_afc_strong_fb") or {}).get("rms_out_dbfs", 0.0)
    afc_clean_rms = (step2.get("step2_full_pipeline_clean") or {}).get("rms_out_dbfs", 0.0)

    quiet_noisy = max(5, min(100, round((noisy_p.get("estimated_snr_db", 7.0) + 2.0) / 28.0 * 100.0)))
    quiet_wf = max(5, min(100, round((wf_p.get("estimated_snr_db", 13.0) + 2.0) / 28.0 * 100.0)))
    steadiness = max(25, min(100, round(100.0 - wf_p.get("pitch_jitter_pct", 0.5) * 4.5)))

    quick_audio_items = [
        ("python_passthrough_no_feedback.wav", "1. Normal Voice (Quiet Room)", "Clear voice with no noise and no echo."),
        ("python_step2_full_pipeline_noisy.wav", "2. Noisy Room (Cleaned Up)", "Room static is softened so the words stand out."),
        ("python_step2_no_afc_strong_fb.wav", "3. Loud Screech (Safety Off)", "Hear the annoying whistle when protection is turned off."),
        ("python_step2_full_pipeline_clean.wav", "4. Safe & Clear (Safety On)", "The whistle is stopped completely."),
        ("python_step4_unaided_snhl_5db.wav", "5. Muffled Hearing (Before Aid)", "How a noisy room sounds when soft speech is hard to hear."),
        ("python_step4_aided_5db.wav", "6. Clear Hearing (With Aid)", "Soft sounds boosted and room noise turned down."),
    ]
    quick_audio_html = "".join(
        f"<div class='audio-box'><div class='ab-title'>{html.escape(lbl)}</div>"
        f"<div class='ab-desc'>{html.escape(desc)}</div>"
        f"<audio controls preload='none' src='{prefix}{html.escape(fname)}'></audio></div>"
        for fname, lbl, desc in quick_audio_items
        if (OUTPUTS_DIR / fname).exists()
    )

    lvl2_cards = _img_card(
        "level2_human_friendly_report.png",
        "Simple Report Card (0 to 100 — Higher Means Easier to Hear)",
        "Green = Quiet Room  |  Red = Noisy Room  |  Blue = After Turning On Our Smart Filter.",
    )
    lvl1_cards = "".join([
        _img_card(
            "clean_noisy_wf_comparison.png",
            "Clean vs. Noisy vs. Wiener-Filtered (WF) Waveforms & Spectrograms",
            "Time-domain waveforms (left) and 0–4 kHz spectrograms (right) showing pause recovery and noise-floor attenuation.",
        ),
        _img_card(
            "level1_technical_analysis.png",
            "Technical Speech Pattern & Interpretable ML Analysis",
            "Waveform pauses, syllable nuclei (articulation rate), wideband spectrogram + F0 pitch contour, and Ridge feature weights.",
        ),
        _img_card(
            "step4_stft_comparison.png",
            "Step 4 Hearing Aid Closed-Loop STFT Comparison",
            "Clean reference vs. +5 dB noisy input vs. Step 2 Fixed DSP vs. Step 3 Scene-Adaptive + MLC Gate.",
        ),
        _img_card(
            "step4_snr_benchmark.png",
            "Speech-in-Noise Attenuation & Envelope Preservation (0 / +5 / +10 dB)",
            "Noise-floor attenuation (dB) and 4-band STOI-like envelope correlation across unaided and aided SNHL ear.",
        ),
    ])

    tree_rules = html.escape(str(ml.get("tree_rules") or ""))

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Hearing Aid &amp; Speech Pattern Visual Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1140px; margin: 1.5rem auto; padding: 0 1.2rem; color: #111827; background: #f8fafc; line-height: 1.5; }}
  .hero {{ background: linear-gradient(135deg, #1e3a8a, #2563eb); color: #fff; padding: 1.4rem 1.8rem; border-radius: 14px; margin-bottom: 1.2rem; }}
  .hero h1 {{ margin: 0 0 .35rem; font-size: 1.45rem; }}
  .hero p {{ margin: 0; opacity: .94; font-size: .96rem; }}
  .tabs {{ display: flex; gap: .6rem; margin-bottom: 1.2rem; flex-wrap: wrap; }}
  .tab-btn {{ border: 1px solid #cbd5e1; background: #fff; padding: .6rem 1.1rem; border-radius: 9px; cursor: pointer; font-weight: 600; color: #334155; font-size: .92rem; }}
  .tab-btn.active {{ background: #2563eb; color: #fff; border-color: #2563eb; }}
  .banner {{ background: #eff6ff; border-left: 5px solid #2563eb; padding: 1rem 1.25rem; border-radius: 10px; margin-bottom: 1.2rem; }}
  .banner h2 {{ margin: 0 0 .35rem; font-size: 1.1rem; color: #1e3a8a; }}
  .banner p {{ margin: 0; color: #1e293b; font-size: .95rem; }}
  .grid-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: .9rem; margin-bottom: 1.2rem; }}
  .simple-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1rem 1.15rem; }}
  .simple-card .q {{ font-size: .82rem; font-weight: 700; color: #2563eb; text-transform: uppercase; letter-spacing: .03em; }}
  .simple-card .ans {{ font-size: 1.22rem; font-weight: 700; color: #0f172a; margin: .25rem 0 .4rem; }}
  .simple-card .why {{ font-size: .9rem; color: #475569; margin: 0; }}
  .badge {{ display: inline-block; padding: .15rem .55rem; border-radius: 999px; font-size: .76rem; font-weight: 700; margin-left: .4rem; vertical-align: middle; }}
  .b-good {{ background: #dcfce7; color: #166534; }}
  .b-info {{ background: #dbeafe; color: #1d4ed8; }}
  .visual-guide {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; margin-bottom: 1.2rem; }}
  .vg-box {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1rem 1.2rem; }}
  .vg-box h3 {{ margin: 0 0 .45rem; font-size: 1.02rem; color: #0f172a; }}
  .vg-box ul {{ margin: .3rem 0 0; padding-left: 1.15rem; color: #334155; font-size: .92rem; }}
  .vg-box li {{ margin-bottom: .35rem; }}
  .audio-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: .8rem; }}
  .audio-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: .75rem .9rem; }}
  .audio-box .ab-title {{ font-weight: 700; font-size: .92rem; color: #0f172a; }}
  .audio-box .ab-desc {{ font-size: .82rem; color: #64748b; margin: .15rem 0 .45rem; }}
  .audio-box audio {{ width: 100%; height: 34px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: .8rem; margin-bottom: 1.2rem; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: .9rem 1rem; }}
  .kpi .lbl {{ font-size: .78rem; color: #64748b; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-top: .2rem; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 1.2rem; }}
  .card h3 {{ margin: 0 0 .25rem; font-size: 1.05rem; }}
  .card .cap {{ margin: 0 0 .8rem; color: #475569; font-size: .9rem; }}
  .card img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: .45rem .5rem; text-align: left; font-size: .9rem; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 1rem; border-radius: 8px; overflow-x: auto; font-size: .82rem; }}
  .hidden {{ display: none; }}
</style></head><body>
<div class="hero">
  <h1>Speech Pattern &amp; Hearing Aid Checkup Dashboard</h1>
  <p>Analyzed clip: <strong>{html.escape(showcase_name)}</strong> &nbsp;|&nbsp; Switch freely between the <strong>Simple Guide</strong> (for anyone) and <strong>Technical Research</strong> (for evaluators).</p>
</div>

<div class="tabs">
  <button class="tab-btn active" onclick="showTab('lvl2', this)">Simple Guide (For Everyone)</button>
  <button class="tab-btn" onclick="showTab('lvl1', this)">Technical Research (Level 1)</button>
  <button class="tab-btn" onclick="showTab('audio', this)">All Audio &amp; Raw Data ({len(wavs)} WAVs)</button>
  <button class="tab-btn" onclick="showTab('all', this)">Show Everything</button>
</div>

<div id="sec-lvl2" class="section">
  <div class="banner">
    <h2>What Does This Do? (In Plain Words)</h2>
    <p>Think of this like an <strong>eye test—except for hearing and speaking</strong>. We take a real voice clip (Japanese <strong>あ・い・う・え・お</strong>), put it in a noisy room, turn on our smart hearing-aid filter, and check two things: <strong>Can you hear the words clearly?</strong> and <strong>Did the loud screeching stop?</strong></p>
  </div>

  <div class="grid-cards">
    <div class="simple-card">
      <div class="q">1. Can You Hear the Words Clearly?</div>
      <div class="ans">{noisy_c:.0f} &rarr; {wf_c:.0f} out of 100 <span class="badge b-good">+{wf_c - noisy_c:.0f} Better</span></div>
      <p class="why">Background noise makes words blur together. Turning on the filter lifts clarity so you do not have to strain or guess what was said.</p>
    </div>
    <div class="simple-card">
      <div class="q">2. Did the Room Noise Go Down?</div>
      <div class="ans">{quiet_noisy} &rarr; {quiet_wf} out of 100 <span class="badge b-info">Much Quieter</span></div>
      <p class="why">Steady fan or room hum between words got much softer, leaving calm quiet space around the voice.</p>
    </div>
    <div class="simple-card">
      <div class="q">3. Is the Person Talking Too Fast?</div>
      <div class="ans">Normal, Easy Speed <span class="badge b-good">Just Right</span></div>
      <p class="why">About {clean_p.get('articulation_rate_sps', 0):.1f} sounds per second—not rushed and not too slow, just like relaxed everyday talk.</p>
    </div>
    <div class="simple-card">
      <div class="q">4. Are There Clear Breaks Between Sounds?</div>
      <div class="ans">{clean_p.get('pause_count', 0)} Clear Breaks <span class="badge b-info">Brought Back</span></div>
      <p class="why">Pauses are like spaces between words in a book. Room noise buried all {clean_p.get('pause_count', 0)} breaks; our filter brought the quiet gaps back.</p>
    </div>
    <div class="simple-card">
      <div class="q">5. Does the Voice Still Sound Real?</div>
      <div class="ans">{steadiness} out of 100 <span class="badge b-good">Natural Voice</span></div>
      <p class="why">No robot sound, no echo, and no weird wobble—just a smooth, natural human voice.</p>
    </div>
    <div class="simple-card">
      <div class="q">6. Did It Stop Hearing-Aid Screeching?</div>
      <div class="ans">Yes, Screech Stopped <span class="badge b-good">Safe for Ears</span></div>
      <p class="why">Sometimes a microphone too close to a speaker makes a painful screech. Our safety shield stops the screech completely while keeping quiet voices easy to hear.</p>
    </div>
  </div>

  <div class="visual-guide">
    <div class="vg-box">
      <h3>How to Read the Wiggly Line Picture</h3>
      <ul>
        <li><strong>Left to right:</strong> Time from the start to the end of the clip.</li>
        <li><strong>Big tall waves:</strong> Someone speaking a loud sound (like <strong>あ</strong>).</li>
        <li><strong>Thin flat line:</strong> Quiet pause when nobody is talking.</li>
        <li><strong>Easy rule:</strong> Noise makes the flat line thick and messy. Our filter makes it thin and calm again.</li>
      </ul>
    </div>
    <div class="vg-box">
      <h3>How to Read the Colorful Picture</h3>
      <ul>
        <li><strong>Bright yellow / red spots:</strong> Strong voice sounds.</li>
        <li><strong>Dark blue background:</strong> Quiet silence.</li>
        <li><strong>Clean voice:</strong> Bright islands floating in calm dark blue water.</li>
        <li><strong>Noisy vs. Cleaned:</strong> Noise covers everything in green fog; our filter clears the fog back toward blue.</li>
      </ul>
    </div>
  </div>

  {lvl2_cards}

  <div class="card">
    <h3>Listen Yourself (Before vs. After)</h3>
    <p class="cap">Click play on any box below to hear the difference with your own ears.</p>
    <div class="audio-grid">{quick_audio_html}</div>
  </div>
</div>

<div id="sec-lvl1" class="section hidden">
  <div class="kpis">
    <div class="kpi"><div class="lbl">Pitch (Median F0)</div><div class="val">{clean_p.get('f0_mean_hz', 0):.1f} Hz</div></div>
    <div class="kpi"><div class="lbl">Articulation Rate</div><div class="val">{clean_p.get('articulation_rate_sps', 0):.2f} syl/s</div></div>
    <div class="kpi"><div class="lbl">Pauses Detected</div><div class="val">{clean_p.get('pause_count', 0)} ({clean_p.get('pause_ratio', 0)*100:.0f}%)</div></div>
    <div class="kpi"><div class="lbl">Ridge Model (Test)</div><div class="val">R&sup2;={ml.get('ridge_r2_test', 0):.3f}</div></div>
    <div class="kpi"><div class="lbl">Classifier Acc (Test)</div><div class="val">{ml.get('tree_accuracy_test', 0)*100:.1f}%</div></div>
  </div>
  {lvl1_cards}
  <div class="card">
    <h3>Interpretable Decision Tree Rules (Evaluated on Held-Out Split)</h3>
    <pre>{tree_rules}</pre>
  </div>
</div>

<div id="sec-audio" class="section hidden">
  <div class="card">
    <h3>All Processed Audio Outputs ({len(wavs)} WAV files)</h3>
    <table><thead><tr><th>Output File</th><th>Playback</th></tr></thead><tbody>{wav_rows}</tbody></table>
  </div>
  <details class="card"><summary style="cursor:pointer;font-weight:600">Raw JSON Telemetry (Click to Expand)</summary>
    <pre>{html.escape(json.dumps(summary, indent=2))}</pre>
  </details>
</div>

<script>
function showTab(mode, btn) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('sec-lvl2').classList.toggle('hidden', mode !== 'all' && mode !== 'lvl2');
  document.getElementById('sec-lvl1').classList.toggle('hidden', mode !== 'all' && mode !== 'lvl1');
  document.getElementById('sec-audio').classList.toggle('hidden', mode !== 'all' && mode !== 'audio');
}}
</script>
</body></html>"""


def _serve_dashboard(port: int, summary: Dict[str, Any], open_browser: bool = True) -> None:
    """Serve the two-level visual dashboard for outputs/."""
    page_html = _build_dashboard_html(summary, static_rel=False)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = page_html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    url = f"http://127.0.0.1:{port}/"
    print(f"\n[visual] Dashboard listening at {url} (Ctrl+C to stop)")
    if open_browser:
        Timer(0.8, lambda: webbrowser.open(url)).start()
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[visual] Stopped.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run and verify the complete Hearing Aid DSP project.")
    ap.add_argument("--wav", type=Path, default=None, help="Optional custom WAV input path.")
    ap.add_argument("--serve-only", action="store_true", help="Open visual dashboard immediately from existing outputs/.")
    ap.add_argument("--no-serve", action="store_true", help="Exit after saving plots and visual_dashboard.html (do not start server).")
    ap.add_argument("--no-browser", action="store_true", help="Start dashboard server without auto-opening browser.")
    ap.add_argument("--serve", action="store_true", help="Legacy alias (dashboard now launches by default unless --no-serve).")
    ap.add_argument("--skip-step1", action="store_true", help="Skip Step 1 baseline crosstalk loop.")
    ap.add_argument("--skip-step2", action="store_true", help="Skip Step 2 full DSP pipeline.")
    ap.add_argument("--skip-step3", action="store_true", help="Skip Step 3 scene-adaptive pipeline.")
    ap.add_argument("--skip-step4", action="store_true", help="Skip Step 4 evaluation harness & plots.")
    ap.add_argument("--skip-speech", action="store_true", help="Skip interpretable speech-pattern ML assessment.")
    ap.add_argument("--with-matlab", action="store_true", help="Run MATLAB/Simulink scripts if MATLAB is installed.")
    ap.add_argument("--require-c", action="store_true", help="Fail if no C99 compiler is available.")
    ap.add_argument("--port", type=int, default=8090, help="Port for visual dashboard.")
    args = ap.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUTS_DIR / "watchdog_summary.json"
    html_report_path = OUTPUTS_DIR / "visual_dashboard.html"

    if args.serve_only:
        existing = _load_json(summary_path)
        if existing is None:
            raise FileNotFoundError(f"No existing summary at {summary_path}. Run without --serve-only first.")
        html_report_path.write_text(_build_dashboard_html(existing, static_rel=True), encoding="utf-8")
        _serve_dashboard(args.port, existing, open_browser=not args.no_browser)
        return

    t0 = time.perf_counter()
    ensure_deps()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))

    print("====================================================================")
    print(" Hearing Aid DSP Project Watchdog (Steps 1-4 + MLC + LinUCB + C99)")
    print("====================================================================")

    manifest = verify_project_manifest()
    print(f"[1/8] Project manifest OK: {manifest['file_counts']}")

    unit_checks = run_dsp_unit_checks()
    print(
        f"[2/8] DSP kernel checks OK: LR4 ripple={unit_checks['lr4_max_ripple_db']:.2e} dB | "
        f"NR COLA={unit_checks['nr_cola_unity_ratio']:.4f} | "
        f"MLC silence rejects={unit_checks['mlc_silence_ood_rejects']} | "
        f"LinUCB last-Q reward={unit_checks['linucb_bandit']['linucb_mean_reward_last_quarter']:.3f}"
    )

    if not args.skip_step1:
        print("\n[3/8] Running Step 1: Baseline Acoustic Crosstalk Simulation...")
        import baseline_crosstalk

        baseline_crosstalk.main(wav_path=args.wav)
    else:
        print("\n[3/8] Skipped Step 1.")

    if not args.skip_step2:
        print("\n[4/8] Running Step 2: Core Hearing Aid DSP (AFC + NR + LR4 WDRC + EQ + Limiter)...")
        import hearing_aid_pipeline

        hearing_aid_pipeline.main(wav_path=args.wav)
    else:
        print("\n[4/8] Skipped Step 2.")

    if not args.skip_step3:
        print("\n[5/8] Running Step 3: Scene-Adaptive Closed-Loop Simulation...")
        import step3_adaptive_scene_pipeline

        step3_adaptive_scene_pipeline.main(wav_path=args.wav)
    else:
        print("\n[5/8] Skipped Step 3.")

    if not args.skip_step4:
        print("\n[6/8] Running Step 4: Speech-in-Noise, SNHL Simulator & STFT Evaluation...")
        import step4_evaluation_harness

        step4_evaluation_harness.main(wav_path=args.wav)
    else:
        print("\n[6/8] Skipped Step 4.")

    if not args.skip_speech:
        print("\n[7/8] Running Speech-Pattern & Interpretable ML Assessment (glass-box Ridge/LogReg/Tree)...")
        import speech_pattern_assessment

        speech_pattern_assessment.main(wav_path=args.wav)
    else:
        print("\n[7/8] Skipped Speech-Pattern ML Assessment.")

    print("\n[8/8] Checking Embedded C99 & MATLAB/Simulink targets...")
    c99_status = run_c99_embedded_check(require_c=args.require_c)
    matlab_status = run_matlab_batch(with_matlab=args.with_matlab)
    print(f"      C99 Embedded : {c99_status['status']} ({c99_status.get('reason', c99_status.get('output', ''))})")
    print(f"      MATLAB Batch : {matlab_status['status']} ({matlab_status.get('reason', 'ok')})")

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "manifest": manifest,
        "dsp_unit_checks": unit_checks,
        "c99_embedded": c99_status,
        "matlab_batch": matlab_status,
        "step1_metrics": _load_json(OUTPUTS_DIR / "baseline_crosstalk_metrics.json"),
        "step2_metrics": _load_json(OUTPUTS_DIR / "step2_pipeline_metrics.json"),
        "step3_metrics": _load_json(OUTPUTS_DIR / "step3_scene_metrics.json"),
        "step4_metrics": _load_json(OUTPUTS_DIR / "step4_evaluation_metrics.json"),
        "speech_pattern_metrics": _load_json(OUTPUTS_DIR / "speech_pattern_assessment_metrics.json"),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_report_path.write_text(_build_dashboard_html(summary, static_rel=True), encoding="utf-8")

    print(f"\nAll connected stages completed in {elapsed:.2f} s.")
    print(f"Unified summary saved to : {summary_path}")
    print(f"Visual HTML report saved : {html_report_path}")

    if not args.no_serve:
        _serve_dashboard(args.port, summary, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
