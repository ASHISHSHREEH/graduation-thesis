import os
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate

S = Path(os.environ.get("CPC2_ROOT", r"D:\My projects\thesis\clarity_CPC2_data")) / "clarity_data" / "scenes"
for cec in ("CEC1", "CEC2"):
    refs = sorted(p for p in (S / cec).glob("*_target_ref.wav") if not p.name.startswith("._"))
    anech = [p for p in (S / cec).glob("*_target_anechoic.wav") if not p.name.startswith("._")]
    print(f"{cec}: target_ref={len(refs)}  target_anechoic={len(anech)}")
    for r in refs[:5]:
        a = r.with_name(r.name.replace("_target_ref", "_target_anechoic"))
        if not a.exists():
            print("   no anechoic for", r.name)
            continue
        fr, x = wavfile.read(r)
        fa, y = wavfile.read(a)
        x, y = x[:, 0].astype(float), y[:, 0].astype(float)
        n = min(len(x), len(y))
        c = correlate(x[:n], y[:n], mode="full", method="fft")
        lag = int(np.argmax(np.abs(c))) - (n - 1)
        corr = np.corrcoef(x[:n], np.roll(y[:n], lag))[0, 1]
        print(f"   {r.name[:6]}  fs={fr}/{fa}  len={len(x)}/{len(y)}  lag={lag}  "
              f"corr={corr:.3f}  level_ratio={np.std(x) / np.std(y):.2f}")