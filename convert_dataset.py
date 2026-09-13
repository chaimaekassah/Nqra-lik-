"""
convert_dataset.py
Convertit les fichiers Ogg (renommés .wav) du dataset en vrais WAV 22050Hz mono
compatible XTTS v2 — utilise soundfile + scipy (pas besoin de ffmpeg).
"""
import os, sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
import wave
import struct

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "xtts_darija", "dataset")
WAV_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "xtts_darija", "wavs")
TARGET_SR   = 22050
os.makedirs(WAV_OUT_DIR, exist_ok=True)

ogg_files = sorted([f for f in os.listdir(DATASET_DIR) if f.lower().endswith(".wav")])
print(f"Converting {len(ogg_files)} Ogg files -> WAV {TARGET_SR}Hz mono...")

converted = []
for fname in ogg_files:
    src = os.path.join(DATASET_DIR, fname)
    dst = os.path.join(WAV_OUT_DIR, fname)
    if os.path.exists(dst):
        print(f"  [skip] {fname}")
        converted.append(dst)
        continue
    try:
        data, sr = sf.read(src, always_2d=False)
        # Mono
        if data.ndim > 1:
            data = data.mean(axis=1)
        # Resample to 22050
        if sr != TARGET_SR:
            g = gcd(TARGET_SR, sr)
            up, down = TARGET_SR // g, sr // g
            data = resample_poly(data, up, down).astype(np.float32)
        else:
            data = data.astype(np.float32)
        # Normalize to int16
        peak = np.abs(data).max()
        if peak > 0:
            data = data / peak * 0.95
        pcm = (data * 32767).astype(np.int16)
        # Write WAV
        sf.write(dst, pcm, TARGET_SR, subtype="PCM_16")
        dur = len(pcm) / TARGET_SR
        print(f"  [OK] {fname} ({dur:.1f}s)")
        converted.append(dst)
    except Exception as e:
        print(f"  [ERR] {fname}: {e}")

print(f"\nConverted {len(converted)} files -> {WAV_OUT_DIR}")

# Build speaker_reference.wav from the 3 largest (longest) files
sizes = [(os.path.getsize(p), p) for p in converted]
sizes.sort(reverse=True)
top = [p for _, p in sizes[:5]]

ref_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "xtts_darija", "speaker_reference.wav")
all_pcm = []
for fpath in top:
    d, _ = sf.read(fpath, dtype="int16")
    all_pcm.append(d)

combined = np.concatenate(all_pcm)
sf.write(ref_path, combined, TARGET_SR, subtype="PCM_16")
dur_ref = len(combined) / TARGET_SR
print(f"\nSpeaker reference: {ref_path}")
print(f"  Duration: {dur_ref:.1f}s | Files used: {[os.path.basename(p) for p in top]}")
