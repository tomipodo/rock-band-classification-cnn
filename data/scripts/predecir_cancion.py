#!/usr/bin/env python3
"""Clasifica un MP3/audio nuevo con MusicCNN (ventanas + soft voting)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from music_cnn import (  # noqa: E402
    MODEL_HEIGHT,
    MODEL_WIDTH,
    SpecAugment,
    normalize_spec,
    resize_spec,
)

PRUEBAS_DIR = ROOT / "pruebas"
CANCIONES_DIR = PRUEBAS_DIR / "canciones"
SALIDAS_DIR = PRUEBAS_DIR / "salidas"

# Mismos parámetros que generar_espectrogramas.py / evaluar_tta.py
SR = 22050
DURATION = 30.0
HOP_LENGTH = 512
N_MELS = 128
N_FFT = 2048
FMIN = 20
FMAX = 11025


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
    width = int(SR * DURATION / HOP_LENGTH) + 1
    if db.shape[1] < width:
        db = np.pad(db, ((0, 0), (0, width - db.shape[1])), mode="constant", constant_values=db.min())
    elif db.shape[1] > width:
        db = db[:, :width]
    return db.astype(np.float32)


def extract_windows(mp3_path: Path, n_windows: int, seed: int) -> tuple[np.ndarray, list[float]]:
    """Genera n ventanas de 30 s en offsets repartidos por la canción."""
    y, _ = librosa.load(mp3_path, sr=SR, mono=True)
    duration = len(y) / SR
    if duration <= DURATION:
        offsets = [0.0] * n_windows
    else:
        max_start = duration - DURATION
        rng = random.Random(seed)
        offsets = [rng.uniform(0.0, max_start) for _ in range(n_windows)]

    specs = []
    for off in offsets:
        start = int(off * SR)
        end = start + int(DURATION * SR)
        chunk = y[start:end]
        spec = audio_to_melspec(chunk)
        spec = normalize_spec(spec)
        spec = resize_spec(spec, MODEL_HEIGHT, MODEL_WIDTH)
        specs.append(spec[..., np.newaxis])
    return np.stack(specs, axis=0), offsets


def format_probs(classes: list[str], probs: np.ndarray, top: int) -> list[dict]:
    order = np.argsort(probs)[::-1][:top]
    return [
        {"band": classes[i], "probability": float(probs[i])}
        for i in order
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predice la banda de un audio que NO está en el dataset de entrenamiento."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Ruta al MP3/WAV/FLAC/M4A (ej. pruebas/canciones/hey_jude.mp3)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "resultados" / "run_20260520_132518",
        help="Corrida con clases.json y modelo entrenado",
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--windows", type=int, default=12, help="Ventanas de 30 s a muestrear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top", type=int, default=5, help="Top-N clases a mostrar")
    parser.add_argument(
        "--expected",
        type=str,
        default=None,
        help="Banda esperada (solo informativo, ej. beatles)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Título de la canción (solo informativo)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Guardar JSON en pruebas/salidas/",
    )
    args = parser.parse_args()

    audio_path = args.audio.resolve()
    if not audio_path.exists():
        raise SystemExit(f"No existe el audio: {audio_path}")

    run_dir = args.run_dir.resolve()
    model_path = (args.model or (run_dir / "modelo_music_cnn.keras")).resolve()
    clases_path = run_dir / "clases.json"
    if not model_path.exists():
        raise SystemExit(f"No existe el modelo: {model_path}")
    if not clases_path.exists():
        raise SystemExit(f"No existe clases.json en: {run_dir}")

    classes = json.loads(clases_path.read_text(encoding="utf-8"))

    print(f"Audio:   {audio_path}")
    print(f"Modelo:  {model_path}")
    print(f"Ventanas: {args.windows} (seed={args.seed})")
    if args.title:
        print(f"Título:  {args.title}")
    if args.expected:
        print(f"Esperado: {args.expected}")

    print("\nExtrayendo ventanas ...")
    x, offsets = extract_windows(audio_path, args.windows, args.seed)
    duration_min = librosa.get_duration(path=audio_path)
    print(f"  Duración: {duration_min / 60:.1f} min | offsets (s): {[round(o, 1) for o in offsets]}")

    print("Cargando modelo ...")
    model = tf.keras.models.load_model(model_path, custom_objects={"SpecAugment": SpecAugment})

    print("Prediciendo ...")
    probs = model.predict(x, verbose=0)
    avg_probs = probs.mean(axis=0)
    pred_idx = int(np.argmax(avg_probs))
    pred_band = classes[pred_idx]

    # Voto duro por ventana
    votes = np.argmax(probs, axis=1)
    vote_counts = np.bincount(votes, minlength=len(classes))
    hard_idx = int(np.argmax(vote_counts))
    hard_band = classes[hard_idx]

    print("\n" + "=" * 60)
    print("RESULTADO (soft voting — promedio de probabilidades)")
    print("=" * 60)
    print(f"  Predicción: {pred_band}  ({avg_probs[pred_idx] * 100:.1f}%)")
    print(f"  Voto duro:  {hard_band}  ({vote_counts[hard_idx]}/{args.windows} ventanas)")

    if args.expected:
        ok = pred_band == args.expected
        print(f"  ¿Coincide con lo esperado? {'SÍ ✓' if ok else 'NO ✗'}")

    print(f"\nTop {args.top}:")
    for row in format_probs(classes, avg_probs, args.top):
        bar = "█" * int(row["probability"] * 30)
        print(f"  {row['band']:30s} {row['probability']*100:5.1f}%  {bar}")

    print("\nPor ventana:")
    for i, (off, p) in enumerate(zip(offsets, probs), 1):
        idx = int(np.argmax(p))
        print(f"  ventana {i:02d} @ {off:6.1f}s → {classes[idx]:30s} {p[idx]*100:5.1f}%")

    if args.save:
        SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_name = f"{stamp}_{audio_path.stem}.json"
        payload = {
            "audio": str(audio_path),
            "title": args.title,
            "expected": args.expected,
            "prediction_soft": pred_band,
            "prediction_hard": hard_band,
            "confidence_soft": float(avg_probs[pred_idx]),
            "windows": args.windows,
            "offsets_seconds": offsets,
            "top": format_probs(classes, avg_probs, args.top),
            "per_window": [
                {"offset": off, "band": classes[int(np.argmax(p))], "confidence": float(np.max(p))}
                for off, p in zip(offsets, probs)
            ],
            "model": str(model_path),
            "run_dir": str(run_dir),
        }
        out_path = SALIDAS_DIR / out_name
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nGuardado: {out_path}")


if __name__ == "__main__":
    main()
