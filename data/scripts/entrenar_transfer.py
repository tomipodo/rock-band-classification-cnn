#!/usr/bin/env python3
"""Entrena un modelo de transfer learning sobre espectrogramas.

Two-stage:
  Fase 1: backbone congelado, entrena solo el head (LR alto, pocas épocas)
  Fase 2: descongela las últimas N capas del backbone, fine-tune (LR muy bajo)

NO toca music_cnn.py / entrenar_convnet.py / la corrida MusicCNN existente.
Las salidas van a:
  resultados/transfer_run_<TIMESTAMP>/
  checkpoints/transfer_run_<TIMESTAMP>/
"""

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

from transfer_cnn import (  # noqa: E402
    MODEL_HEIGHT,
    MODEL_WIDTH,
    SPEC_DIR,
    SUPPORTED_BACKBONES,
    build_transfer_model,
    load_split_arrays,
    make_callbacks,
    song_level_vote,
    unfreeze_top,
)

RESULTS_DIR = ROOT / "resultados"
CHECKPOINTS_DIR = ROOT / "checkpoints"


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
    parser = argparse.ArgumentParser(description="Transfer learning sobre espectrogramas")
    parser.add_argument(
        "--backbone",
        type=str,
        default="efficientnet_b0",
        choices=list(SUPPORTED_BACKBONES.keys()),
    )
    parser.add_argument("--phase1-epochs", type=int, default=15,
                        help="Épocas con backbone congelado (solo head)")
    parser.add_argument("--phase2-epochs", type=int, default=35,
                        help="Épocas de fine-tuning con backbone descongelado")
    parser.add_argument("--phase1-lr", type=float, default=1e-3)
    parser.add_argument("--phase2-lr", type=float, default=1e-5)
    parser.add_argument("--unfreeze-layers", type=int, default=30,
                        help="Capas finales del backbone a descongelar en fase 2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--spec-dir", type=Path, default=SPEC_DIR,
                        help="Directorio de espectrogramas a usar")
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Nombre fijo de la corrida (default: transfer_run_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument("--quick", action="store_true",
                        help="Corrida corta para probar (5+10 épocas)")
    args = parser.parse_args()

    if args.quick:
        args.phase1_epochs = 5
        args.phase2_epochs = 10
        args.patience = 4

    set_seed(args.seed)

    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print(f"Backbone: {args.backbone}")
    print(f"Espectrogramas: {args.spec_dir}")

    x_train, y_train, _, class_to_idx, classes = load_split_arrays("train", spec_dir=args.spec_dir)
    x_val, y_val, _, _, _ = load_split_arrays("validate", class_to_idx, args.spec_dir)
    x_test, y_test, _, _, _ = load_split_arrays("test", class_to_idx, args.spec_dir)

    print(f"Train: {len(y_train)} ventanas | Validate: {len(y_val)} | Test: {len(y_test)}")
    print(f"Clases ({len(classes)}): {classes}")
    print(f"Input shape: ({MODEL_HEIGHT}, {MODEL_WIDTH}, 1)")

    y_train_oh = to_categorical(y_train, num_classes=len(classes))
    y_val_oh = to_categorical(y_val, num_classes=len(classes))

    model, backbone = build_transfer_model(
        num_classes=len(classes),
        backbone_name=args.backbone,
        learning_rate=args.phase1_lr,
        freeze_backbone=True,
    )
    print("\n--- Modelo (fase 1, backbone congelado) ---")
    model.summary()
    print(f"Backbone trainable params: {sum(tf.keras.backend.count_params(w) for w in backbone.trainable_weights):,}")

    run_tag = args.run_tag or ("transfer_run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    checkpoint_dir = CHECKPOINTS_DIR / run_tag
    run_dir = RESULTS_DIR / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "clases.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")

    callbacks_p1 = make_callbacks(checkpoint_dir, patience=args.patience)
    # Renombramos los checkpoints de fase 1 para no pisar los de fase 2
    for cb in callbacks_p1:
        if isinstance(cb, tf.keras.callbacks.ModelCheckpoint):
            p = Path(cb.filepath)
            cb.filepath = str(p.with_name(f"fase1_{p.name}"))

    print("\n=== FASE 1: head only ===")
    t0 = time.perf_counter()
    history_p1 = model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.phase1_epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks_p1,
        verbose=1,
    )
    duration_p1 = time.perf_counter() - t0

    # --- FASE 2: fine-tuning ---
    unfrozen_count = unfreeze_top(backbone, n_layers=args.unfreeze_layers)
    print(f"\n=== FASE 2: fine-tune ({unfrozen_count} capas descongeladas) ===")

    # Recompilar con LR bajo
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.phase2_lr),
        loss=loss,
        metrics=["accuracy"],
    )
    callbacks_p2 = make_callbacks(checkpoint_dir, patience=args.patience)
    # Mantener checkpoints de fase 2 con prefijo distinto
    for cb in callbacks_p2:
        if isinstance(cb, tf.keras.callbacks.ModelCheckpoint):
            p = Path(cb.filepath)
            cb.filepath = str(p.with_name(f"fase2_{p.name.replace('fase1_', '')}"))

    last_epoch_p1 = len(history_p1.history["accuracy"])
    t1 = time.perf_counter()
    history_p2 = model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        initial_epoch=last_epoch_p1,
        epochs=last_epoch_p1 + args.phase2_epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks_p2,
        verbose=1,
    )
    duration_p2 = time.perf_counter() - t1

    # Combinar history
    full_history = {}
    for key in history_p1.history.keys() | history_p2.history.keys():
        full_history[key] = list(history_p1.history.get(key, [])) + list(history_p2.history.get(key, []))

    model_path = run_dir / "modelo_transfer.keras"
    model.save(model_path)

    pd.DataFrame(full_history).to_csv(run_dir / "historial_entrenamiento.csv", index=False)

    print("\n--- Evaluando splits ---")
    evals = {
        "train": evaluate_split(model, "train", class_to_idx, classes, args.spec_dir),
        "validate": evaluate_split(model, "validate", class_to_idx, classes, args.spec_dir),
        "test": evaluate_split(model, "test", class_to_idx, classes, args.spec_dir),
    }

    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = {
        "run_tag": run_tag,
        "duration_phase1_seconds": duration_p1,
        "duration_phase2_seconds": duration_p2,
        "duration_total_seconds": duration_p1 + duration_p2,
        "unfrozen_layers": unfrozen_count,
        "params": params,
        "classes": classes,
        "train_windows": len(y_train),
        "validate_windows": len(y_val),
        "test_windows": len(y_test),
        "best_val_accuracy": float(max(full_history.get("val_accuracy", [0]))),
        "best_val_loss": float(min(full_history.get("val_loss", [float("inf")]))),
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
    (run_dir / "resumen.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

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
    print(f"\nPara TTA: ./venv/bin/python data/scripts/evaluar_tta.py "
          f"--run-dir {run_dir} --model {model_path} --tta-windows 16")


if __name__ == "__main__":
    main()
