#!/usr/bin/env python3
"""Entrena MusicCNN sobre espectrogramas mel con evaluación por ventana y por canción."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.utils import to_categorical

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from music_cnn import (  # noqa: E402
    MODEL_HEIGHT,
    MODEL_WIDTH,
    SPEC_DIR,
    build_music_cnn,
    load_split_arrays,
    make_callbacks,
    song_level_vote,
)

RESULTS_DIR = ROOT / "resultados"


def set_seed(seed: int) -> None:
    import os
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def evaluate_split(
    model: tf.keras.Model,
    split: str,
    class_to_idx: dict[str, int],
    idx_to_class: list[str],
    spec_dir: Path,
) -> dict:
    x, y, song_keys, _, _ = load_split_arrays(split, class_to_idx, spec_dir)
    probs = model.predict(x, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    window_acc = float(np.mean(y_pred == y))
    song_acc, y_true_s, y_pred_s = song_level_vote(y, y_pred, song_keys)

    report_window = classification_report(
        y, y_pred, target_names=idx_to_class, output_dict=True, zero_division=0
    )
    report_song = classification_report(
        y_true_s, y_pred_s, target_names=idx_to_class, output_dict=True, zero_division=0
    )

    return {
        "split": split,
        "n_windows": len(y),
        "n_songs": len(y_true_s),
        "window_accuracy": window_acc,
        "song_accuracy": song_acc,
        "classification_report_window": report_window,
        "classification_report_song": report_song,
        "confusion_matrix_window": confusion_matrix(y, y_pred).tolist(),
        "confusion_matrix_song": confusion_matrix(y_true_s, y_pred_s).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena MusicCNN en espectrogramas")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--spec-dir", type=Path, default=SPEC_DIR)
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Nombre fijo de la corrida (default: run_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument("--quick", action="store_true", help="Corrida corta (15 épocas) para probar")
    args = parser.parse_args()

    if args.quick:
        args.epochs = 15
        args.patience = 5

    set_seed(args.seed)

    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print(f"Espectrogramas: {args.spec_dir}")

    x_train, y_train, _, class_to_idx, classes = load_split_arrays("train", spec_dir=args.spec_dir)
    x_val, y_val, _, _, _ = load_split_arrays("validate", class_to_idx, args.spec_dir)
    x_test, y_test, _, _, _ = load_split_arrays("test", class_to_idx, args.spec_dir)

    print(f"Train: {len(y_train)} ventanas | Validate: {len(y_val)} | Test: {len(y_test)}")
    print(f"Clases ({len(classes)}): {classes}")
    print(f"Input shape: ({MODEL_HEIGHT}, {MODEL_WIDTH}, 1)")

    y_train_oh = to_categorical(y_train, num_classes=len(classes))
    y_val_oh = to_categorical(y_val, num_classes=len(classes))

    model = build_music_cnn(len(classes), learning_rate=args.lr)
    model.summary()

    run_tag = args.run_tag or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    checkpoint_dir = ROOT / "checkpoints" / run_tag
    run_dir = RESULTS_DIR / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    callbacks = make_callbacks(checkpoint_dir, patience=args.patience)

    t0 = time.perf_counter()
    history = model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )
    duration = time.perf_counter() - t0

    # Guardar modelo final (con mejores pesos si EarlyStopping restauró)
    model_path = run_dir / "modelo_music_cnn.keras"
    model.save(model_path)

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(run_dir / "historial_entrenamiento.csv", index=False)

    evals = {
        "train": evaluate_split(model, "train", class_to_idx, classes, args.spec_dir),
        "validate": evaluate_split(model, "validate", class_to_idx, classes, args.spec_dir),
        "test": evaluate_split(model, "test", class_to_idx, classes, args.spec_dir),
    }

    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    summary = {
        "run_tag": run_tag,
        "duration_seconds": duration,
        "params": params,
        "classes": classes,
        "train_windows": len(y_train),
        "validate_windows": len(y_val),
        "test_windows": len(y_test),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "best_val_loss": float(min(history.history["val_loss"])),
        "evaluations": {
            split: {
                "window_accuracy": ev["window_accuracy"],
                "song_accuracy": ev["song_accuracy"],
                "n_windows": ev["n_windows"],
                "n_songs": ev["n_songs"],
            }
            for split, ev in evals.items()
        },
    }

    (run_dir / "clases.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    (run_dir / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for split, ev in evals.items():
        pd.DataFrame(ev["classification_report_window"]).transpose().to_csv(
            run_dir / f"{split}_window_classification_report.csv"
        )
        pd.DataFrame(ev["classification_report_song"]).transpose().to_csv(
            run_dir / f"{split}_song_classification_report.csv"
        )

    print("\n" + "=" * 60)
    print("RESULTADOS")
    print("=" * 60)
    for split in ("validate", "test"):
        ev = evals[split]
        print(
            f"{split:>10}: ventana={ev['window_accuracy']:.1%}  "
            f"canción={ev['song_accuracy']:.1%}  "
            f"({ev['n_songs']} canciones)"
        )
    print(f"\nModelo: {model_path}")
    print(f"Resumen: {run_dir / 'resumen.json'}")


if __name__ == "__main__":
    main()
