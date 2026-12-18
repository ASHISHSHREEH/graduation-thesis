"""Sanity check for the CPC2 dataset layout. Usage: python cpc2_check.py"""
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("CPC2_ROOT", r"D:\My projects\thesis\clarity_CPC2_data")) / "clarity_data"
META = ROOT / "metadata"
print("ROOT:", ROOT, "| exists:", ROOT.exists())

# 1) every training record has its audio file
print("\n[1] Training files")
for m in sorted(META.glob("CEC*.train.*.json")):
    cec, _, k = m.name.split(".")[:3]
    recs = json.loads(m.read_text())
    folder = ROOT / "HA_outputs" / f"train.{k}" / cec
    miss = [r["signal"] for r in recs if not (folder / f"{r['signal']}.wav").exists()]
    print(f"  {m.name:22s} records={len(recs):5d} missing={len(miss)}", miss[:2])

# 2) where are all JSON files (train, eval, labels)?
print("\n[2] All JSON files in the dataset")
for p in sorted(ROOT.parent.rglob("*.json")):
    print("  ", p.relative_to(ROOT.parent))

# 3) one example record and one listener
print("\n[3] Examples")
rec = json.loads((META / "CEC2.train.1.json").read_text())[0]
print("  record:", rec)
lis = json.loads((META / "listeners.json").read_text())
print("  listener:", next(iter(lis.items())))
print("  number of listeners:", len(lis))