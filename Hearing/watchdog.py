"""One command to connect, verify, and run the entire Hearing Aid DSP project:

    python watchdog.py

Options:
    --wav PATH       Run Step 1, Step 2, and Step 3 using a custom input WAV file
    --skip-step1     Skip Step 1 baseline crosstalk simulation
    --skip-step2     Skip Step 2 full hearing-aid DSP pipeline
    --skip-step3     Skip Step 3 scene-adaptive simulation
    --skip-step4     Skip Step 4 speech-in-noise, SNHL & STFT evaluation harness
    --with-matlab    Execute MATLAB/Simulink scripts in batch mode if MATLAB is installed
    --require-c      Fail if no C compiler (gcc/clang) is found for embedded C99 check
    --serve          Launch a local browser audition dashboard for all generated WAVs & metrics
    --port N         Port for --serve dashboard (default: 8090)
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

REQUIRED_PYTHON = {"numpy": "numpy", "scipy": "scipy"}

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


def _serve_dashboard(port: int, summary: Dict[str, Any]) -> None:
    """Serve a lightweight zero-dependency HTML audio & telemetry dashboard for outputs/."""
    wavs = sorted(OUTPUTS_DIR.glob("*.wav"))
    rows = "\n".join(
        f"<tr><td><code>{html.escape(w.name)}</code></td>"
        f"<td><audio controls preload='none' src='/outputs/{html.escape(w.name)}'></audio></td></tr>"
        for w in wavs
    )
    pngs = sorted(OUTPUTS_DIR.glob("*.png"))
    img_blocks = "\n".join(
        f"<div><h3>{html.escape(p.name)}</h3>"
        f"<img src='/outputs/{html.escape(p.name)}' style='max-width:100%;border:1px solid #e5e7eb;border-radius:8px'></div>"
        for p in pngs
    )
    page_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Hearing Aid DSP Watchdog Dashboard</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }}
  h1 {{ margin-bottom: .25rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0 2rem; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; padding: .5rem; text-align: left; }}
  pre {{ background: #f3f4f6; padding: 1rem; border-radius: 8px; overflow-x: auto; font-size: .85rem; }}
</style></head><body>
<h1>Hearing Aid DSP Pipeline Dashboard</h1>
<p>Generated by <code>watchdog.py</code>. Audition Step 1–Step 4 outputs and STFT diagnostics below.</p>
<h2>Audio Outputs ({len(wavs)} WAV files)</h2>
<table><thead><tr><th>File</th><th>Player</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Step 4 Spectrogram &amp; SNR Plots ({len(pngs)} figures)</h2>
{img_blocks}
<h2>Unified Watchdog Summary</h2>
<pre>{html.escape(json.dumps(summary, indent=2))}</pre>
</body></html>"""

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
    print(f"\n[serve] Dashboard listening at {url} (Ctrl+C to stop)")
    Timer(0.8, lambda: webbrowser.open(url)).start()
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[serve] Stopped.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run and verify the complete Hearing Aid DSP project.")
    ap.add_argument("--wav", type=Path, default=None, help="Optional custom WAV input path.")
    ap.add_argument("--skip-step1", action="store_true", help="Skip Step 1 baseline crosstalk loop.")
    ap.add_argument("--skip-step2", action="store_true", help="Skip Step 2 full DSP pipeline.")
    ap.add_argument("--skip-step3", action="store_true", help="Skip Step 3 scene-adaptive pipeline.")
    ap.add_argument("--skip-step4", action="store_true", help="Skip Step 4 evaluation harness & plots.")
    ap.add_argument("--with-matlab", action="store_true", help="Run MATLAB/Simulink scripts if MATLAB is installed.")
    ap.add_argument("--require-c", action="store_true", help="Fail if no C99 compiler is available.")
    ap.add_argument("--serve", action="store_true", help="Open a local HTML audio dashboard after running.")
    ap.add_argument("--port", type=int, default=8090, help="Port for --serve dashboard.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ensure_deps()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))

    print("====================================================================")
    print(" Hearing Aid DSP Project Watchdog (Steps 1-4 + MLC + LinUCB + C99)")
    print("====================================================================")

    manifest = verify_project_manifest()
    print(f"[1/7] Project manifest OK: {manifest['file_counts']}")

    unit_checks = run_dsp_unit_checks()
    print(
        f"[2/7] DSP kernel checks OK: LR4 ripple={unit_checks['lr4_max_ripple_db']:.2e} dB | "
        f"NR COLA={unit_checks['nr_cola_unity_ratio']:.4f} | "
        f"MLC silence rejects={unit_checks['mlc_silence_ood_rejects']} | "
        f"LinUCB last-Q reward={unit_checks['linucb_bandit']['linucb_mean_reward_last_quarter']:.3f}"
    )

    if not args.skip_step1:
        print("\n[3/7] Running Step 1: Baseline Acoustic Crosstalk Simulation...")
        import baseline_crosstalk

        baseline_crosstalk.main(wav_path=args.wav)
    else:
        print("\n[3/7] Skipped Step 1.")

    if not args.skip_step2:
        print("\n[4/7] Running Step 2: Core Hearing Aid DSP (AFC + NR + LR4 WDRC + EQ + Limiter)...")
        import hearing_aid_pipeline

        hearing_aid_pipeline.main(wav_path=args.wav)
    else:
        print("\n[4/7] Skipped Step 2.")

    if not args.skip_step3:
        print("\n[5/7] Running Step 3: Scene-Adaptive Closed-Loop Simulation...")
        import step3_adaptive_scene_pipeline

        step3_adaptive_scene_pipeline.main(wav_path=args.wav)
    else:
        print("\n[5/7] Skipped Step 3.")

    if not args.skip_step4:
        print("\n[6/7] Running Step 4: Speech-in-Noise, SNHL Simulator & STFT Evaluation...")
        import step4_evaluation_harness

        step4_evaluation_harness.main(wav_path=args.wav)
    else:
        print("\n[6/7] Skipped Step 4.")

    print("\n[7/7] Checking Embedded C99 & MATLAB/Simulink targets...")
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
    }
    summary_path = OUTPUTS_DIR / "watchdog_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nAll connected stages completed in {elapsed:.2f} s.")
    print(f"Unified summary saved to: {summary_path}")

    if args.serve:
        _serve_dashboard(args.port, summary)


if __name__ == "__main__":
    main()
