"""
convert_dataset.py
Convertit les sources du dossier dataset/ (souvent de l'Opus/Ogg
renommé .wav) en vrais WAV PCM 16-bit 22050 Hz mono dans wavs/.

N'écrase pas speaker_reference.wav ni model.pth.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

DATASET_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "xtts_darija",
    "dataset",
)
WAV_OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "xtts_darija",
    "wavs",
)
META_CSV = os.path.join(DATASET_DIR, "metadata.csv")
META_CSV_TRAIN = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "xtts_darija",
    "metadata.csv",
)
TARGET_SR = 22050
XTTS_MAX_SECONDS = 12.0

FFMPEG_CANDIDATES = [
    os.environ.get("FFMPEG_PATH", ""),
    r"F:\ffmpeg-9.0.1-full_build-shared\ffmpeg-9.0.1-full_build-shared\bin\ffmpeg.exe",
    shutil.which("ffmpeg") or "",
]


def find_ffmpeg() -> str:
    for path in FFMPEG_CANDIDATES:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "ffmpeg introuvable. Installez-le ou définissez FFMPEG_PATH."
    )


def convert_one(ffmpeg: str, src: str, dst: str) -> None:
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        src,
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "-c:a",
        "pcm_s16le",
        dst,
    ]
    subprocess.run(cmd, check=True)


def wav_duration_seconds(path: str) -> float:
    import wave

    with wave.open(path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or TARGET_SR
        return frames / float(rate)


def parse_metadata(path: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("PK"):
                raise ValueError(
                    f"{path} est un fichier Excel/ZIP, pas un CSV texte."
                )
            parts = line.split("|")
            if len(parts) < 2:
                raise ValueError(f"{path}:{line_no} format invalide (attendu id|texte|texte)")
            utt_id = os.path.splitext(parts[0].strip())[0]
            text = parts[1].strip()
            if not utt_id or not text:
                raise ValueError(f"{path}:{line_no} id ou texte vide")
            rows.append((utt_id, text))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reconvertit aussi les WAV déjà présents dans wavs/",
    )
    args = parser.parse_args()

    os.makedirs(WAV_OUT_DIR, exist_ok=True)
    ffmpeg = find_ffmpeg()

    if not os.path.isfile(META_CSV):
        print(f"[ERR] metadata.csv manquant: {META_CSV}", file=sys.stderr)
        return 1

    rows = parse_metadata(META_CSV)
    shutil.copyfile(META_CSV, META_CSV_TRAIN)

    source_wavs = sorted(
        f for f in os.listdir(DATASET_DIR) if f.lower().endswith(".wav")
    )
    meta_ids = {utt_id for utt_id, _ in rows}
    file_ids = {os.path.splitext(name)[0] for name in source_wavs}

    missing_audio = sorted(meta_ids - file_ids)
    extra_audio = sorted(file_ids - meta_ids)
    if missing_audio:
        print("[ERR] Dans metadata.csv mais sans fichier audio:")
        for name in missing_audio:
            print(f"  - {name}.wav")
        return 1
    if extra_audio:
        print("[WARN] Fichiers audio sans ligne metadata:")
        for name in extra_audio:
            print(f"  - {name}.wav")

    converted = 0
    skipped = 0
    long_clips: list[tuple[str, float]] = []

    for fname in source_wavs:
        src = os.path.join(DATASET_DIR, fname)
        dst = os.path.join(WAV_OUT_DIR, fname)
        if os.path.isfile(dst) and not args.force:
            print(f"  [skip] {fname}")
            skipped += 1
        else:
            convert_one(ffmpeg, src, dst)
            print(f"  [OK] {fname}")
            converted += 1
        try:
            dur = wav_duration_seconds(dst)
            if dur > XTTS_MAX_SECONDS:
                long_clips.append((fname, dur))
        except Exception as exc:
            print(f"  [WARN] durée illisible pour {fname}: {exc}")

    print(f"\nConvertis: {converted} | déjà présents: {skipped} | total wavs/: {len(source_wavs)}")
    print(f"Lignes metadata: {len(rows)}")
    print(f"CSV d'entraînement: {META_CSV_TRAIN}")

    if long_clips:
        print(
            f"\n[WARN] {len(long_clips)} clip(s) > {XTTS_MAX_SECONDS:.0f}s "
            "(XTTS ignore souvent ces extraits à l'entraînement) :"
        )
        for name, dur in long_clips:
            print(f"  - {name}: {dur:.1f}s")

    print("\nspeaker_reference.wav et model.pth n'ont pas été modifiés.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
