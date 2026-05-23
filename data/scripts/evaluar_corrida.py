#!/usr/bin/env python3
"""Genera reportes de evaluación para una corrida ya entrenada."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from music_cnn import load_split_arrays, song_level_vote  # noqa: E402
from entrenar_convnet import evaluate_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa un modelo MusicCNN guardado")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Ruta al .keras (default: run-dir/modelo_music_cnn.keras)",
    )
    parser.add_argument("--spec-dir", type=Path, default=ROOT / "data" / "spectrograms")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    model_path = args.model or (run_dir / "modelo_music_cnn.keras")
    if not model_path.exists():
        raise SystemExit(f"No existe el modelo: {model_path}")

    classes = json.loads((run_dir / "clases.json").read_text(encoding="utf-8"))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"SpecAugment": __import__("music_cnn", fromlist=["SpecAugment"]).SpecAugment},
    )

    evals = {
        split: evaluate_split(model, split, class_to_idx, classes, args.spec_dir)
        for split in ("train", "validate", "test")
    }

    summary = {
        "run_dir": str(run_dir),
        "model": str(model_path),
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

    print("=" * 60)
    for split in ("validate", "test"):
        ev = evals[split]
        print(
            f"{split:>10}: ventana={ev['window_accuracy']:.1%}  "
            f"canción={ev['song_accuracy']:.1%}  ({ev['n_songs']} canciones)"
        )
    print(f"\nResumen: {run_dir / 'resumen.json'}")


if __name__ == "__main__":
    main()
