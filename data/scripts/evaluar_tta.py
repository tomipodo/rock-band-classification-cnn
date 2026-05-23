#!/usr/bin/env python3
"""Evalúa un modelo MusicCNN comparando 4 estrategias:

1. Voto duro entre ventanas (lo que estábamos haciendo)
2. Promedio de probabilidades entre ventanas (soft voting)
3. Soft voting + TTA: extrae N ventanas extra por canción desde el MP3
4. Promedio de soft voting clásico + TTA
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from music_cnn import (  # noqa: E402
    MODEL_HEIGHT,
    MODEL_WIDTH,
    SPEC_DIR,
    SpecAugment,
    load_split_arrays,
    normalize_spec,
    resize_spec,
)

RAW_DIR = ROOT / "data" / "raw"
SPLITS_PATH = ROOT / "data" / "splits" / "splits.csv"

# Compatibles con generar_espectrogramas.py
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


def audio_to_melspec(y: np.ndarray) -> np.ndarray:
    target_len = int(SR * DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0,
    )
    db = librosa.power_to_db(mel, ref=np.max)
    width = int(SR * DURATION / HOP_LENGTH) + 1
    if db.shape[1] < width:
        db = np.pad(db, ((0, 0), (0, width - db.shape[1])), mode="constant", constant_values=db.min())
    elif db.shape[1] > width:
        db = db[:, :width]
    return db.astype(np.float32)


def extract_extra_windows(mp3_path: Path, n_extra: int, seed: int = 123) -> np.ndarray:
    """Genera n_extra ventanas adicionales en offsets aleatorios."""
    y, sr = librosa.load(mp3_path, sr=SR, mono=True)
    duration = len(y) / SR
    if duration <= DURATION:
        offsets = [0.0] * n_extra
    else:
        max_start = duration - DURATION
        rng = random.Random(seed)
        offsets = [rng.uniform(0.0, max_start) for _ in range(n_extra)]

    specs = []
    for off in offsets:
        start = int(off * SR)
        end = start + int(DURATION * SR)
        chunk = y[start:end]
        spec = audio_to_melspec(chunk)
        spec = normalize_spec(spec)
        spec = resize_spec(spec, MODEL_HEIGHT, MODEL_WIDTH)
        specs.append(spec)
    return np.stack(specs, axis=0)


def load_test_songs() -> list[dict]:
    songs = []
    for row in csv.DictReader(SPLITS_PATH.open(encoding="utf-8")):
        if row["split"] != "test":
            continue
        band = row["band"]
        tid = int(row["track_id"])
        title = row["title"]
        mp3 = RAW_DIR / band / f"{tid:03d}_{slugify(title)}.mp3"
        if mp3.exists():
            songs.append({"band": band, "track_id": tid, "title": title, "mp3": mp3})
    return songs


def voto_duro(probs: np.ndarray, song_keys: list[str], y: np.ndarray, n_classes: int):
    groups = defaultdict(list)
    for i, k in enumerate(song_keys):
        groups[k].append(i)
    y_true, y_pred = [], []
    for k in sorted(groups):
        idxs = groups[k]
        votes = np.argmax(probs[idxs], axis=1)
        counts = np.bincount(votes, minlength=n_classes)
        y_pred.append(int(np.argmax(counts)))
        y_true.append(int(y[idxs[0]]))
    return np.array(y_true), np.array(y_pred)


def soft_voting(probs: np.ndarray, song_keys: list[str], y: np.ndarray):
    groups = defaultdict(list)
    for i, k in enumerate(song_keys):
        groups[k].append(i)
    y_true, y_pred = [], []
    for k in sorted(groups):
        idxs = groups[k]
        avg_probs = probs[idxs].mean(axis=0)
        y_pred.append(int(np.argmax(avg_probs)))
        y_true.append(int(y[idxs[0]]))
    return np.array(y_true), np.array(y_pred)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación con soft voting y TTA")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument(
        "--spec-dir",
        type=Path,
        default=None,
        help="Directorio de espectrogramas (default: lee spec_dir de resumen.json o data/spectrograms)",
    )
    parser.add_argument("--tta-windows", type=int, default=8, help="Ventanas extra TTA por canción")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    model_path = args.model or (run_dir / "modelo_music_cnn.keras")
    classes = json.loads((run_dir / "clases.json").read_text(encoding="utf-8"))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    spec_dir = args.spec_dir
    if spec_dir is None:
        resumen_path = run_dir / "resumen.json"
        if resumen_path.exists():
            resumen = json.loads(resumen_path.read_text(encoding="utf-8"))
            spec_dir = Path(resumen.get("params", {}).get("spec_dir", SPEC_DIR))
        else:
            spec_dir = SPEC_DIR
    spec_dir = Path(spec_dir).resolve()

    print(f"Cargando modelo: {model_path}")
    print(f"Espectrogramas: {spec_dir}")
    model = tf.keras.models.load_model(model_path, custom_objects={"SpecAugment": SpecAugment})

    print("\n[1/3] Predicciones sobre ventanas originales (test) ...")
    x_test, y_test, song_keys, _, _ = load_split_arrays("test", class_to_idx, spec_dir=spec_dir)
    n_orig = len(x_test) // max(len(set(song_keys)), 1)
    probs_orig = model.predict(x_test, verbose=0)

    print("\n[2/3] Voto duro:")
    yt, yp = voto_duro(probs_orig, song_keys, y_test, n_classes)
    acc_hard = (yt == yp).mean()
    print(f"  Accuracy: {acc_hard:.4f}  ({(yt==yp).sum()}/{len(yt)})")

    print("\n[3/3] Soft voting (promedio de probabilidades):")
    yt, yp_soft = soft_voting(probs_orig, song_keys, y_test)
    acc_soft = (yt == yp_soft).mean()
    print(f"  Accuracy: {acc_soft:.4f}  ({(yt==yp_soft).sum()}/{len(yt)})")

    if args.tta_windows <= 0:
        return

    print(f"\n[TTA] Extrayendo {args.tta_windows} ventanas extra por canción desde MP3 ...")
    songs = load_test_songs()
    print(f"  Canciones de test: {len(songs)}")

    # acumulador por canción: clave 'band/track_id'
    extra_probs_per_song: dict[str, np.ndarray] = {}
    for i, s in enumerate(songs, 1):
        try:
            wins = extract_extra_windows(s["mp3"], args.tta_windows, seed=42 + s["track_id"])
        except Exception as e:
            print(f"  [WARN] {s['mp3'].name}: {e}")
            continue
        p = model.predict(wins, verbose=0)
        key = f"{s['band']}/{s['track_id']:03d}"
        extra_probs_per_song[key] = p
        if i % 20 == 0 or i == len(songs):
            print(f"  {i}/{len(songs)}")

    # Combinar: soft voting con (8 originales + N extra)
    groups = defaultdict(list)
    for i, k in enumerate(song_keys):
        groups[k].append(i)

    y_true, y_pred_tta = [], []
    for k in sorted(groups):
        idxs = groups[k]
        orig = probs_orig[idxs]
        all_probs = orig
        if k in extra_probs_per_song:
            all_probs = np.concatenate([orig, extra_probs_per_song[k]], axis=0)
        avg = all_probs.mean(axis=0)
        y_pred_tta.append(int(np.argmax(avg)))
        y_true.append(int(y_test[idxs[0]]))

    y_true = np.array(y_true)
    y_pred_tta = np.array(y_pred_tta)
    acc_tta = (y_true == y_pred_tta).mean()

    print("\n" + "=" * 60)
    print(f"RESULTADOS EN TEST (por canción, {len(y_true)} canciones)")
    print("=" * 60)
    print(f"  Voto duro ({n_orig} ventanas/canción):          {acc_hard*100:5.2f}%")
    print(f"  Soft voting ({n_orig} ventanas):                {acc_soft*100:5.2f}%   (Δ {(acc_soft-acc_hard)*100:+.2f})")
    print(f"  Soft voting + TTA ({n_orig+args.tta_windows} ventanas):  {acc_tta*100:5.2f}%   (Δ {(acc_tta-acc_hard)*100:+.2f})")

    # Reportes detallados
    print("\n--- classification_report con TTA ---")
    print(classification_report(y_true, y_pred_tta, target_names=classes, zero_division=0))

    print("--- confusion matrix con TTA ---")
    cm = confusion_matrix(y_true, y_pred_tta)
    header = "        " + "".join(f"{c[:4]:>5}" for c in classes)
    print(header)
    for i, c in enumerate(classes):
        row = "".join(f"{v:>5}" for v in cm[i])
        print(f"{c[:6]:>6}  {row}  (n={cm[i].sum()})")

    # Guardar reporte
    out = {
        "voto_duro_orig": float(acc_hard),
        "soft_voting_orig": float(acc_soft),
        "soft_voting_tta_total_windows": n_orig + args.tta_windows,
        "soft_voting_tta": float(acc_tta),
    }
    (run_dir / "resumen_tta.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    df = pd.DataFrame(
        classification_report(y_true, y_pred_tta, target_names=classes, output_dict=True, zero_division=0)
    ).transpose()
    df.to_csv(run_dir / "test_tta_classification_report.csv")
    print(f"\nGuardado: {run_dir / 'resumen_tta.json'}")


if __name__ == "__main__":
    main()
