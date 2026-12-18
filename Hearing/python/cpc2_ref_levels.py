import os
from pathlib import Path

import numpy as np
from scipy.io import wavfile

S = Path(os.environ.get("CPC2_ROOT", r"D:\My projects\thesis\clarity_CPC2_data")) / "clarity_data" / "scenes"

def rms_db(path):
    _, x = wavfile.read(path)
    x = x.astype(np.float64) / 32768.0
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)

for cec in ("CEC1", "CEC2"):
    ref_db, an_db = [], []
    for r in sorted((S / cec).glob("*_target_ref.wav")):
        if r.name.startswith("._"):
            continue
        a = r.with_name(r.name.replace("_target_ref", "_target_anechoic"))
        if a.exists():
            ref_db.append(rms_db(r))
            an_db.append(rms_db(a))
    ref_db, an_db = np.array(ref_db), np.array(an_db)
    print(f"{cec}: n={len(ref_db)}")
    print(f"   target_ref      RMS dB: mean={ref_db.mean():6.2f}  std={ref_db.std():5.2f}  "
          f"min={ref_db.min():6.2f}  max={ref_db.max():6.2f}")
    print(f"   target_anechoic RMS dB: mean={an_db.mean():6.2f}  std={an_db.std():5.2f}  "
          f"min={an_db.min():6.2f}  max={an_db.max():6.2f}")    
    d = ref_db - an_db
    print(f"   difference (ref - anechoic) dB: mean={d.mean():6.2f}  std={d.std():5.2f}")