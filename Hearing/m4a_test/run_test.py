"""Test the pronunciation system on the Tokyo-University .m4a recordings.

Transcodes each clip to 16 kHz mono WAV, renders the technical layer
(waveform + spectrogram + pitch), scores it through the running API
against all five vowels, and prints a two-level report.
"""
import os, io, json, wave, subprocess, urllib.request, urllib.error
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# Hearing/ project root, derived from this file's location (Hearing/m4a_test/run_test.py)
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(SRC, "m4a_test")
os.makedirs(OUT, exist_ok=True)
SR = 16000
API = "http://127.0.0.1:8000/api/evaluate"
LABELS = ["a", "i", "u", "e", "o"]
KANA = {"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お"}
FILES = [f"Tokyo University of Information Sciences {i}.m4a" for i in range(3, 8)]


def transcode(src, dst):
    subprocess.run([FFMPEG, "-y", "-i", src, "-ac", "1", "-ar", str(SR),
                    "-sample_fmt", "s16", dst], check=True, capture_output=True)


def post_eval(wav_path, target, scale="1.00"):
    with open(wav_path, "rb") as fh:
        wav = fh.read()
    boundary = "----tuistest"
    def part(name, val):
        return (f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="{name}"\r\n\r\n{val}\r\n').encode()
    body = part("target", target) + part("scale", scale)
    body += (f"--{boundary}\r\nContent-Disposition: form-data; "
             f'name="file"; filename="clip.wav"\r\n'
             f"Content-Type: audio/wav\r\n\r\n").encode() + wav + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(API, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def render_technical(y, sr, fname, best, png):
    """Waveform + spectrogram (0-4 kHz) + pitch track -> PNG (technical layer)."""
    t = np.arange(len(y)) / sr
    f0, vflag, _ = librosa.pyin(y, fmin=65, fmax=400, sr=sr,
                                frame_length=1024)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), facecolor="#05080f",
                           gridspec_kw={"height_ratios": [1, 1.6]})
    for a in ax:
        a.set_facecolor("#030609")
        a.tick_params(colors="#94a3b8", labelsize=8)
        for s in a.spines.values():
            s.set_color("#1c2d44")

    ax[0].plot(t, y, color="#2dd4bf", linewidth=0.5)
    ax[0].set_ylabel("amplitude", color="#94a3b8", fontsize=9)
    ax[0].set_title(f"{fname}   —   best match {KANA[best['v']]} "
                    f"({best['v']})  overall {best['overall']}/100",
                    color="#e2e8f0", fontsize=11, pad=8)
    ax[0].set_xlim(0, t[-1])

    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=128)),
                                ref=np.max)
    img = ax[1].imshow(S, origin="lower", aspect="auto", cmap="magma",
                       extent=[0, t[-1], 0, sr / 2])
    ax[1].set_ylim(0, 4000)
    ax[1].set_ylabel("frequency (Hz)", color="#94a3b8", fontsize=9)
    ax[1].set_xlabel("time (s)", color="#94a3b8", fontsize=9)

    ft = np.linspace(0, t[-1], len(f0))
    ax[1].plot(ft, f0, color="#fbbf24", linewidth=1.4, label="pitch F0")
    ax[1].legend(loc="upper right", fontsize=8, facecolor="#0b1120",
                 edgecolor="#1c2d44", labelcolor="#e2e8f0")

    fig.tight_layout()
    fig.savefig(png, dpi=110, facecolor="#05080f")
    plt.close(fig)
    med_f0 = float(np.nanmedian(f0)) if np.any(~np.isnan(f0)) else None
    return med_f0


def plain_summary(v, overall, heard, confus):
    k = KANA[v]
    if overall >= 80:   head = f"Great — a clear “{k}”."
    elif overall >= 60: head = f"Good attempt at “{k}”."
    elif overall >= 40: head = f"Getting closer to “{k}”."
    else:               head = f"Did not sound like “{k}” yet."
    if confus:
        head += f" It leaned toward “{KANA.get(confus, confus)}”."
    return head


def main():
    results = []
    for fname in FILES:
        src = os.path.join(SRC, fname)
        stem = f"tuis_{fname.split()[-1].split('.')[0]}"
        wav = os.path.join(OUT, stem + ".wav")
        transcode(src, wav)
        y, sr = librosa.load(wav, sr=SR, mono=True)
        dur = len(y) / sr

        # Score against every vowel; keep the best-matching one.
        scored = []
        for v in LABELS:
            try:
                r = post_eval(wav, v)
            except urllib.error.URLError as e:
                print("API error:", e); return
            if "error" in r:
                print(f"{fname}: {r['error']}"); scored = []; break
            r["v"] = v
            scored.append(r)
        if not scored:
            continue
        best = max(scored, key=lambda r: r.get("overall") or 0)
        png = os.path.join(OUT, stem + ".png")
        med_f0 = render_technical(y, sr, fname, best, png)

        fm = best.get("formants") or {}
        row = {
            "file": fname, "wav": wav, "png": png,
            "duration_s": round(dur, 2),
            "best_vowel": best["v"],
            "heard_as": best.get("heard_as"),
            "confusable_with": best.get("confusable_with"),
            "overall": best.get("overall"),
            "match": best.get("match"), "clarity": best.get("clarity"),
            "stability": best.get("stability"), "formant": best.get("formant"),
            "F1": fm.get("f1"), "F2": fm.get("f2"),
            "pitch_f0_median": round(med_f0, 1) if med_f0 else None,
            "all_vowels": {r["v"]: r.get("overall") for r in scored},
            "plain": plain_summary(best["v"], best.get("overall") or 0,
                                   best.get("heard_as"), best.get("confusable_with")),
        }
        results.append(row)

        print("\n" + "=" * 68)
        print(f"{fname}   ({row['duration_s']} s)")
        print("-" * 68)
        print("[FOR YOU]   ", row["plain"])
        print("[TECHNICAL] overall={overall}  match={match} clarity={clarity} "
              "stability={stability} formant={formant}".format(**row))
        print(f"            F1={row['F1']}Hz  F2={row['F2']}Hz  "
              f"pitch~{row['pitch_f0_median']}Hz  model-hears={row['heard_as']}")
        print(f"            per-vowel overall: {row['all_vowels']}")
        print(f"            plot -> {png}")

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("\nSaved summary.json and 5 PNGs in", OUT)


if __name__ == "__main__":
    main()
