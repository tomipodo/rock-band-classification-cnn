#!/usr/bin/env python3
"""Genera mel-espectrogramas (.npy) desde MP3 usando splits.csv."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "manifest"
SPLITS_DIR = ROOT / "data" / "splits"
RAW_DIR = ROOT / "data" / "raw"
SPEC_DIR = ROOT / "data" / "spectrograms"

SPLITS_PATH = SPLITS_DIR / "splits.csv"
MANIFEST_PATH = MANIFEST_DIR / "canciones.csv"
PROGRESS_PATH = SPLITS_DIR / "progreso_espectrogramas.json"
SUMMARY_PATH = SPLITS_DIR / "resumen_espectrogramas.json"

# Compatible con notebooks/ConvNet-procesar-imagenes-mejor-corrida.ipynb
SR = 22050
DURATION = 30.0
HOP_LENGTH = 512
N_MELS = 128
N_FFT = 2048
FMIN = 20
FMAX = 11025


def slugify(text: str, max_len: int = 60) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:max_len] or "track"


def mp3_path(band: str, track_id: str, title: str) -> Path:
    return RAW_DIR / band / f"{int(track_id):03d}_{slugify(title)}.mp3"


def expected_width() -> int:
    return int(SR * DURATION / HOP_LENGTH) + 1


def pick_offsets(duration: float, n_windows: int, rng: random.Random) -> list[float]:
    win = DURATION
    if duration <= win:
        return [0.0] * n_windows

    max_start = max(0.0, duration - win)
    if n_windows == 1:
        return [rng.uniform(0.0, max_start)]

    # Ventanas repartidas + algo de jitter para no caer siempre en los mismos puntos
    anchors = [i / (n_windows - 1) for i in range(n_windows)]
    offsets = []
    for anchor in anchors:
        center = anchor * max_start
        jitter = rng.uniform(-max_start * 0.05, max_start * 0.05)
        offsets.append(float(np.clip(center + jitter, 0.0, max_start)))
    return offsets


def audio_to_melspec(y: np.ndarray) -> np.ndarray:
    target_len = int(SR * DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    db = librosa.power_to_db(mel, ref=np.max)
    width = expected_width()
    if db.shape[1] < width:
        db = np.pad(db, ((0, 0), (0, width - db.shape[1])), mode="constant", constant_values=db.min())
    elif db.shape[1] > width:
        db = db[:, :width]
    return db.astype(np.float32)


def process_song(task: dict) -> dict:
    band = task["band"]
    track_id = task["track_id"]
    title = task["title"]
    split = task["split"]
    n_windows = task["n_windows"]
    seed = task["seed"]
    spec_dir = Path(task.get("spec_dir", SPEC_DIR))

    src = mp3_path(band, track_id, title)
    if not src.exists():
        return {"ok": False, "band": band, "track_id": track_id, "title": title, "error": f"mp3 missing: {src}"}

    rng = random.Random(seed)
    y, sr = librosa.load(src, sr=SR, mono=True)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    duration = len(y) / SR
    offsets = pick_offsets(duration, n_windows, rng)

    out_dir = spec_dir / split / band
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify(title)
    written = []
    for idx, offset in enumerate(offsets):
        start = int(offset * SR)
        end = start + int(DURATION * SR)
        chunk = y[start:end]
        spec = audio_to_melspec(chunk)
        out_path = out_dir / f"{int(track_id):03d}_{slug}_w{idx}.npy"
        np.save(out_path, spec)
        try:
            written.append(str(out_path.relative_to(ROOT)))
        except ValueError:
            written.append(str(out_path))

    return {
        "ok": True,
        "band": band,
        "track_id": track_id,
        "title": title,
        "split": split,
        "files": written,
    }


def load_tasks(n_windows: int, seed: int, spec_dir: Path) -> list[dict]:
    manifest = {
        (row["band"], row["track_id"], row["title"]): row
        for row in csv.DictReader(MANIFEST_PATH.open(encoding="utf-8"))
    }
    tasks = []
    for row in csv.DictReader(SPLITS_PATH.open(encoding="utf-8")):
        key = (row["band"], row["track_id"], row["title"])
        if key not in manifest:
            continue
        song_seed = hash((seed, row["band"], row["track_id"], row["title"])) & 0xFFFFFFFF
        tasks.append(
            {
                "band": row["band"],
                "track_id": row["track_id"],
                "title": row["title"],
                "split": row["split"],
                "n_windows": n_windows,
                "seed": song_seed,
                "spec_dir": str(spec_dir),
            }
        )
    return tasks


def write_progress(data: dict) -> None:
    PROGRESS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera espectrogramas mel (.npy)")
    parser.add_argument("--windows", type=int, default=3, help="Ventanas de 30s por canción")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Borrar carpeta de salida antes de generar")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SPEC_DIR,
        help="Directorio de salida (default: data/spectrograms). "
        "Usá otro nombre para no pisar dataset existente.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Ruta del resumen JSON (default: data/splits/resumen_espectrogramas.json o "
        "resumen_espectrogramas_<nombre_out_dir>.json si --out-dir es distinto al default)",
    )
    args = parser.parse_args()

    if not SPLITS_PATH.exists():
        raise SystemExit(f"Falta {SPLITS_PATH}. Corré generar_splits.py primero.")

    out_dir: Path = args.out_dir.resolve()
    if args.clean and out_dir.exists():
        for path in out_dir.rglob("*.npy"):
            path.unlink()

    if args.summary_out is not None:
        summary_path = args.summary_out
    elif out_dir == SPEC_DIR.resolve():
        summary_path = SUMMARY_PATH
    else:
        summary_path = SPLITS_DIR / f"resumen_espectrogramas_{out_dir.name}.json"

    tasks = load_tasks(args.windows, args.seed, out_dir)
    progress = {
        "estado": "corriendo",
        "total_songs": len(tasks),
        "ok": 0,
        "err": 0,
        "files": 0,
        "params": {
            "sr": SR,
            "duration": DURATION,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "width": expected_width(),
            "windows_per_song": args.windows,
        },
    }
    write_progress(progress)

    errors = []
    by_split = defaultdict(int)
    by_band = defaultdict(int)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_song, task): task for task in tasks}
        done = 0
        for future in as_completed(futures):
            result = future.result()
            done += 1
            if result["ok"]:
                progress["ok"] += 1
                progress["files"] += len(result["files"])
                by_split[result["split"]] += len(result["files"])
                by_band[result["band"]] += len(result["files"])
            else:
                progress["err"] += 1
                errors.append(result)
            if done % 20 == 0 or done == len(tasks):
                progress["procesadas"] = done
                write_progress(progress)

    progress["estado"] = "completado"
    progress["procesadas"] = len(tasks)
    write_progress(progress)

    try:
        output_dir_rel = str(out_dir.relative_to(ROOT))
    except ValueError:
        output_dir_rel = str(out_dir)

    summary = {
        "total_songs": len(tasks),
        "ok_songs": progress["ok"],
        "err_songs": progress["err"],
        "total_files": progress["files"],
        "by_split": dict(by_split),
        "by_band": dict(by_band),
        "errors": errors,
        "output_dir": output_dir_rel,
        "params": progress["params"],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Espectrogramas en: {out_dir}")
    print(f"Resumen: {summary_path}")
    print(f"Canciones OK: {progress['ok']}/{len(tasks)}")
    print(f"Archivos .npy: {progress['files']}")
    print("Por split:", dict(by_split))
    if errors:
        print(f"Errores: {len(errors)}")
        for err in errors[:5]:
            print(f"  - {err['band']} / {err['title']}: {err['error']}")


if __name__ == "__main__":
    main()
