"""
split_long_clips.py
====================
Découpe automatiquement les clips audio > 12 secondes en segments courts
compatibles avec l'entraînement XTTS (limite = 11s), en coupant sur les
silences naturels.

Met à jour le metadata.csv du dossier dataset/ en conséquence.

Utilise uniquement la bibliothèque standard + wave + struct (pas de pydub
requis). FFmpeg est utilisé pour la détection de silence via silencedetect.

Usage :
    python split_long_clips.py
    python split_long_clips.py --dry-run   # aperçu sans modifier les fichiers
    python split_long_clips.py --force     # re-découpe même les clips déjà traités
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import wave

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────

_BASE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR   = os.path.join(_BASE, "models", "xtts_darija", "dataset")
WAVS_DIR      = os.path.join(_BASE, "models", "xtts_darija", "wavs")
META_CSV_IN   = os.path.join(DATASET_DIR, "metadata.csv")
META_CSV_ROOT = os.path.join(_BASE, "models", "xtts_darija", "metadata.csv")

XTTS_MAX_SEC  = 11.0   # Limite XTTS (on vise 11s max pour garder une marge)
TARGET_SR     = 22050

SILENCE_THRESH_DB  = -35   # dB : seuil pour détecter un silence
SILENCE_MIN_DUR    = 0.30  # secondes : durée minimale d'un silence significatif

FFMPEG_CANDIDATES = [
    os.environ.get("FFMPEG_PATH", ""),
    r"F:\ffmpeg-9.0.1-full_build-shared\ffmpeg-9.0.1-full_build-shared\bin\ffmpeg.exe",
    shutil.which("ffmpeg") or "",
]


# ──────────────────────────────────────────────
# UTILITAIRES
# ──────────────────────────────────────────────

def find_ffmpeg() -> str:
    for p in FFMPEG_CANDIDATES:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "ffmpeg introuvable. Installez-le ou définissez FFMPEG_PATH."
    )


def ffmpeg_duration(ffmpeg: str, path: str) -> float:
    """
    Lit la durée d'un fichier audio via ffmpeg (supporte WAV, Opus, OGG, MP3…).
    Plus robuste que wave.open() qui ne gère que les vrais WAV PCM.
    """
    # Essai 1 : ffprobe si disponible
    ffprobe = ffmpeg.replace("ffmpeg.exe", "ffprobe.exe").replace("ffmpeg", "ffprobe")
    if os.path.isfile(ffprobe):
        cmd = [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=10
            )
            return float(result.stdout.strip())
        except Exception:
            pass

    # Essai 2 : ffmpeg stderr parsing
    cmd = [
        ffmpeg, "-i", path,
        "-f", "null", "-",
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=30
    )
    for line in result.stderr.splitlines():
        m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", line)
        if m:
            h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return h * 3600 + mn * 60 + s

    raise ValueError(f"Impossible de lire la durée de : {path}")


def detect_silence_points(ffmpeg: str, wav_path: str) -> list[float]:
    """
    Utilise ffmpeg silencedetect pour renvoyer la liste des milieux
    des pauses silencieuses (timestamps en secondes).
    """
    cmd = [
        ffmpeg,
        "-y", "-hide_banner",
        "-i", wav_path,
        "-af", f"silencedetect=noise={SILENCE_THRESH_DB}dB:d={SILENCE_MIN_DUR}",
        "-f", "null", "-",
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    output = result.stderr

    starts, ends = [], []
    for line in output.splitlines():
        m = re.search(r"silence_start:\s*([\d.]+)", line)
        if m:
            starts.append(float(m.group(1)))
        m = re.search(r"silence_end:\s*([\d.]+)", line)
        if m:
            ends.append(float(m.group(1)))

    # Milieu de chaque silence = meilleur point de coupure
    midpoints = []
    for s, e in zip(starts, ends):
        midpoints.append((s + e) / 2.0)

    return midpoints


def choose_cut_points(
    silence_mids: list[float],
    duration: float,
    max_seg: float = XTTS_MAX_SEC,
    min_seg: float = 2.5,
) -> list[float]:
    """
    Choisit les points de coupure optimaux pour que chaque segment
    dure au maximum `max_seg` secondes.

    Stratégie :
    - On cherche la DERNIÈRE pause silencieuse dans la fenêtre
      [seg_start + min_seg, seg_start + max_seg]
    - Si aucune pause dans la fenêtre, on force la coupure au milieu
    - Les segments trop courts (<1s) en fin de découpage sont fusionnés
      avec le segment précédent
    """
    if duration <= max_seg:
        return []

    cuts: list[float] = []
    seg_start = 0.0

    while True:
        remaining = duration - seg_start

        # Le segment restant est assez court → on arrête
        if remaining <= max_seg:
            break

        window_end = seg_start + max_seg

        # Candidats : silences dans [seg_start+min_seg, seg_start+max_seg]
        candidates = [
            m for m in silence_mids
            if seg_start + min_seg < m <= window_end
        ]

        if candidates:
            # Prendre la DERNIERE pause dans la fenêtre
            # (coupe le plus tard possible → segments les plus longs possible)
            cut = max(candidates)
        else:
            # Aucune pause dans la fenêtre → chercher la PREMIERE pause APRÈS max_seg
            after = [m for m in silence_mids if m > window_end]
            if after:
                cut = min(after)       # couper à la prochaine pause disponible
            else:
                cut = window_end       # forcer la coupure brutale (dernier recours)

        cuts.append(cut)
        seg_start = cut

    # ── Filtrer les micro-segments (<1s) en fin de liste ──────────────
    # Si le dernier segment est trop court, on supprime le dernier point
    # de coupure pour le fusionner avec l'avant-dernier.
    while cuts:
        last_seg_dur = duration - cuts[-1]
        if last_seg_dur < 1.0:
            cuts.pop()
        else:
            break

    return sorted(set(cuts))


def extract_segment(
    ffmpeg: str,
    src: str,
    dst: str,
    start: float,
    end: float,
) -> None:
    """Extrait un segment [start, end] en WAV PCM 16-bit 22050 Hz mono."""
    duration = end - start
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.6f}",
        "-t",  f"{duration:.6f}",
        "-i",  src,
        "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le",
        dst,
    ]
    subprocess.run(cmd, check=True)


def split_text_proportionally(text: str, durations: list[float]) -> list[str]:
    """
    Distribue le texte entre les segments proportionnellement
    à leur durée. Tente de couper sur des signes de ponctuation.
    """
    if len(durations) == 1:
        return [text]

    total = sum(durations)
    words = text.split()
    total_words = len(words)

    parts = []
    cursor = 0
    for i, dur in enumerate(durations):
        if i == len(durations) - 1:
            parts.append(" ".join(words[cursor:]))
            break
        count = max(1, round(total_words * dur / total))
        parts.append(" ".join(words[cursor: cursor + count]))
        cursor += count

    return parts


def parse_metadata(path: str) -> list[tuple[str, str]]:
    """Lit le metadata.csv et renvoie [(utt_id, texte), ...]."""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            utt_id = os.path.splitext(parts[0].strip())[0]
            text   = parts[1].strip()
            rows.append((utt_id, text))
    return rows


def write_metadata(path: str, rows: list[tuple[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        for utt_id, text in rows:
            fh.write(f"{utt_id}|{text}|{text}\n")


# ──────────────────────────────────────────────
# LOGIQUE PRINCIPALE
# ──────────────────────────────────────────────

def process(dry_run: bool, force: bool) -> int:
    ffmpeg = find_ffmpeg()
    print(f"[split] FFmpeg : {ffmpeg}")

    if not os.path.isfile(META_CSV_IN):
        print(f"[ERR] metadata.csv introuvable : {META_CSV_IN}", file=sys.stderr)
        return 1

    rows     = parse_metadata(META_CSV_IN)
    meta_map = {utt_id: text for utt_id, text in rows}

    new_rows:     list[tuple[str, str]] = []  # metadata final
    replaced_ids: set[str]              = set()  # IDs remplacés par des sous-clips

    total_split = 0
    total_kept  = 0

    os.makedirs(WAVS_DIR, exist_ok=True)

    for utt_id, text in rows:
        wav_src = os.path.join(DATASET_DIR, f"{utt_id}.wav")

        if not os.path.isfile(wav_src):
            print(f"  [WARN] Absent : {wav_src}")
            new_rows.append((utt_id, text))
            continue

        duration = ffmpeg_duration(ffmpeg, wav_src)

        # ── Clip court → on le garde tel quel ──────────────────────────
        if duration <= XTTS_MAX_SEC:
            wav_dst = os.path.join(WAVS_DIR, f"{utt_id}.wav")
            new_rows.append((utt_id, text))
            total_kept += 1

            if not dry_run and (force or not os.path.isfile(wav_dst)):
                extract_segment(ffmpeg, wav_src, wav_dst, 0.0, duration)
                print(f"  [keep] {utt_id}.wav  ({duration:.1f}s)")
            else:
                print(f"  [keep] {utt_id}.wav  ({duration:.1f}s)  [skip copy]")
            continue

        # ── Clip long → découpage ──────────────────────────────────────
        print(f"\n  [LONG] {utt_id}.wav  ({duration:.1f}s) -> detection des silences...")

        silences = detect_silence_points(ffmpeg, wav_src)
        print(f"         {len(silences)} pause(s) détectée(s) : "
              f"{[round(s,2) for s in silences]}")

        cuts = choose_cut_points(silences, duration)

        # Bornes des segments : 0 → cut1 → cut2 → … → fin
        boundaries = [0.0] + cuts + [duration]
        segments = list(zip(boundaries[:-1], boundaries[1:]))

        durations_segs = [e - s for s, e in segments]
        texts_segs     = split_text_proportionally(text, durations_segs)

        print(f"         → {len(segments)} segment(s) : "
              f"{[round(d,1) for d in durations_segs]}")

        replaced_ids.add(utt_id)
        total_split += 1

        for idx, ((t_start, t_end), seg_text) in enumerate(
            zip(segments, texts_segs), start=1
        ):
            sub_id  = f"{utt_id}_{idx:02d}"
            sub_dst = os.path.join(DATASET_DIR, f"{sub_id}.wav")
            wav_dst = os.path.join(WAVS_DIR,   f"{sub_id}.wav")

            seg_dur = t_end - t_start
            print(f"         [{idx}/{len(segments)}] {sub_id}.wav  "
                  f"{t_start:.2f}s → {t_end:.2f}s  ({seg_dur:.1f}s)")

            if not dry_run:
                extract_segment(ffmpeg, wav_src, sub_dst, t_start, t_end)
                shutil.copy2(sub_dst, wav_dst)

            new_rows.append((sub_id, seg_text))

    # ── Résumé ────────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Clips conservés  : {total_kept}")
    print(f"  Clips découpés   : {total_split}")
    print(f"  Nouveaux clips   : {len(new_rows)}")
    print(f"{'─'*55}")

    if dry_run:
        print("\n[DRY-RUN] Aucun fichier modifié.")
        return 0

    # ── Sauvegarde du nouveau metadata.csv ────────────────────────────
    write_metadata(META_CSV_IN, new_rows)
    shutil.copy2(META_CSV_IN, META_CSV_ROOT)

    print(f"\n[OK] metadata.csv mis à jour : {META_CSV_IN}")
    print(f"[OK] Copie dans             : {META_CSV_ROOT}")
    print(f"[OK] Prêt pour l'entraînement XTTS avec {len(new_rows)} clips.")

    return 0


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Découpe les clips audio > 11s en segments XTTS-compatibles."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Affiche ce qui serait fait sans toucher aux fichiers.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-copie les WAV même s'ils existent déjà dans wavs/.",
    )
    args = parser.parse_args()
    return process(dry_run=args.dry_run, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
