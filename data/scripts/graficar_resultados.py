#!/usr/bin/env python3
"""Genera todos los gráficos de una corrida (MusicCNN o transfer learning)
a partir de los archivos guardados en `resultados/<run>/`.

Outputs (a `resultados/<run>/graficos/`):
  - curva_accuracy.png  → train vs val accuracy por época
  - curva_loss.png      → train vs val loss por época
  - confusion_<split>_ventana.png        → matriz de confusión por ventana
  - confusion_<split>_cancion.png        → matriz de confusión por canción
  - barras_metricas_por_clase_test.png   → precision/recall/f1 por banda en test
  - resumen_metricas.png                 → tabla visual con val/test acc

Útil para el informe del TP: corres una sola línea y te quedan PNGs listos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# macOS + Python.org → certifi para SSL si hace falta (transfer model carga
# preprocess_input). Inocuo para MusicCNN.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except ImportError:
    pass

# Backend no interactivo: corre sin display (terminal pura)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "scripts"))


def plot_curves(hist_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(hist_csv)
    epochs = np.arange(1, len(df) + 1)

    # Accuracy
    plt.figure(figsize=(8, 5))
    if "accuracy" in df:
        plt.plot(epochs, df["accuracy"], label="train accuracy", linewidth=2)
    if "val_accuracy" in df:
        plt.plot(epochs, df["val_accuracy"], label="val accuracy", linewidth=2)
    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.title("Accuracy por época")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "curva_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Loss
    plt.figure(figsize=(8, 5))
    if "loss" in df:
        plt.plot(epochs, df["loss"], label="train loss", linewidth=2)
    if "val_loss" in df:
        plt.plot(epochs, df["val_loss"], label="val loss", linewidth=2)
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.title("Loss por época")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "curva_loss.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  ✓ curva_accuracy.png, curva_loss.png")


def plot_confusion(
    cm: np.ndarray,
    classes: list[str],
    title: str,
    out_path: Path,
    normalize: bool = False,
) -> None:
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm, nan=0.0)
        plot_cm = cm_norm
        fmt = "{:.2f}"
        vmax = 1.0
    else:
        plot_cm = cm
        fmt = "{:d}"
        vmax = cm.max() if cm.size else 1

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(plot_cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Verdadero")

    threshold = vmax / 2.0 if vmax else 0.5
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = plot_cm[i, j]
            if val == 0 and not normalize:
                continue
            ax.text(
                j, i,
                fmt.format(val),
                ha="center", va="center",
                color="white" if val > threshold else "black",
                fontsize=9,
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_barras_metricas(report_csv: Path, out_path: Path, title: str) -> None:
    df = pd.read_csv(report_csv, index_col=0)
    # Sacar filas resumen
    df = df.drop(index=[r for r in ("accuracy", "macro avg", "weighted avg") if r in df.index],
                 errors="ignore")
    df = df.sort_index()

    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(df))
    width = 0.27

    plt.figure(figsize=(12, 6))
    for i, m in enumerate(metrics):
        if m in df.columns:
            plt.bar(x + (i - 1) * width, df[m].values, width, label=m)
    plt.xticks(x, df.index, rotation=45, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def compute_predictions(
    model,
    spec_dir: Path,
    splits: list[str],
    class_to_idx: dict[str, int],
):
    """Devuelve dict[split] = (probs, y_true, song_keys)."""
    from music_cnn import load_split_arrays

    out = {}
    for split in splits:
        x, y, song_keys, _, _ = load_split_arrays(split, class_to_idx, spec_dir)
        probs = model.predict(x, verbose=0)
        out[split] = (probs, y, song_keys)
    return out


def song_level_predictions(probs, y, song_keys):
    from collections import defaultdict
    groups = defaultdict(list)
    for i, k in enumerate(song_keys):
        groups[k].append(i)
    y_true, y_pred = [], []
    for k in sorted(groups):
        idxs = groups[k]
        avg = probs[idxs].mean(axis=0)
        y_pred.append(int(np.argmax(avg)))
        y_true.append(int(y[idxs[0]]))
    return np.array(y_true), np.array(y_pred)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenera gráficos de una corrida")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=None,
                        help="Modelo .keras (si no se pasa busca modelo_music_cnn.keras o modelo_transfer.keras)")
    parser.add_argument(
        "--spec-dir",
        type=Path,
        default=None,
        help="Directorio de espectrogramas (default: lee de resumen.json o usa data/spectrograms)",
    )
    parser.add_argument("--no-matrices", action="store_true",
                        help="Solo curvas (no carga el modelo). Útil si el modelo no está accesible.")
    parser.add_argument("--normalize-cm", action="store_true",
                        help="Matrices de confusión normalizadas por fila (porcentajes)")
    args = parser.parse_args()

    run_dir: Path = args.run_dir.resolve()
    if not run_dir.exists():
        raise SystemExit(f"No existe la corrida: {run_dir}")

    out_dir = run_dir / "graficos"
    out_dir.mkdir(exist_ok=True)
    print(f"Run dir: {run_dir}")
    print(f"Salida: {out_dir}")

    # 1. Curvas (siempre)
    hist_csv = run_dir / "historial_entrenamiento.csv"
    if hist_csv.exists():
        print("\n[1/3] Curvas de entrenamiento ...")
        plot_curves(hist_csv, out_dir)
    else:
        print(f"  ⚠ {hist_csv} no existe; salto curvas.")

    # 2. Barras de precision/recall/f1 (por archivo CSV de classification_report)
    print("\n[2/3] Barras de métricas por clase ...")
    report_map = {
        "test_song": "barras_test_cancion.png",
        "test_window": "barras_test_ventana.png",
        "validate_song": "barras_validate_cancion.png",
        "validate_window": "barras_validate_ventana.png",
        "test_tta": "barras_test_tta.png",
    }
    for prefix, out_name in report_map.items():
        # Busca formatos: <split>_song_classification_report.csv o <split>_classification_report.csv
        candidates = [
            run_dir / f"{prefix}_classification_report.csv",
            run_dir / f"{prefix.replace('_song', '_song')}_classification_report.csv",
        ]
        # Patrones extra para distintos esquemas de nombres
        if prefix == "test_song":
            candidates.append(run_dir / "test_song_classification_report.csv")
        if prefix == "test_tta":
            candidates.append(run_dir / "test_tta_classification_report.csv")

        csv = next((c for c in candidates if c.exists()), None)
        if csv is None:
            continue
        title = f"Métricas por banda — {prefix.replace('_', ' / ')}"
        plot_barras_metricas(csv, out_dir / out_name, title)
        print(f"  ✓ {out_name}")

    # 3. Matrices de confusión (requiere modelo + espectrogramas)
    if args.no_matrices:
        print("\n[3/3] Matrices de confusión SALTADAS (--no-matrices).")
        _save_resumen_metricas(run_dir, out_dir)
        return

    print("\n[3/3] Matrices de confusión (predigo con el modelo) ...")
    model_path = args.model
    if model_path is None:
        for cand_name in ("modelo_transfer.keras", "modelo_music_cnn.keras"):
            cand = run_dir / cand_name
            if cand.exists():
                model_path = cand
                break
    if model_path is None or not Path(model_path).exists():
        print(f"  ⚠ No encontré el modelo en {run_dir}; salto matrices.")
        _save_resumen_metricas(run_dir, out_dir)
        return

    print(f"  Modelo: {model_path}")

    # Cargar clases
    classes_path = run_dir / "clases.json"
    if not classes_path.exists():
        raise SystemExit(f"Falta {classes_path}")
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Spec dir
    spec_dir = args.spec_dir
    if spec_dir is None:
        # Intentar leerlo del resumen
        resumen = run_dir / "resumen.json"
        if resumen.exists():
            data = json.loads(resumen.read_text(encoding="utf-8"))
            spec_dir_str = (data.get("params", {}) or {}).get("spec_dir")
            if spec_dir_str:
                spec_dir = Path(spec_dir_str)
                if not spec_dir.is_absolute():
                    spec_dir = (ROOT / spec_dir).resolve()
        if spec_dir is None or not spec_dir.exists():
            spec_dir = ROOT / "data" / "spectrograms"
    print(f"  Espectrogramas: {spec_dir}")

    # Cargar modelo
    import tensorflow as tf  # noqa: E402
    from music_cnn import SpecAugment  # noqa: E402

    model = tf.keras.models.load_model(str(model_path),
                                        custom_objects={"SpecAugment": SpecAugment})

    # Predicciones por split
    splits = ["train", "validate", "test"]
    preds_by_split = compute_predictions(model, spec_dir, splits, class_to_idx)

    from sklearn.metrics import confusion_matrix as sk_cm

    for split, (probs, y, song_keys) in preds_by_split.items():
        # Ventana
        y_pred = np.argmax(probs, axis=1)
        cm = sk_cm(y, y_pred, labels=list(range(len(classes))))
        title = f"Matriz de confusión — {split} (ventana, {len(y)} muestras)"
        plot_confusion(cm, classes, title,
                       out_dir / f"confusion_{split}_ventana.png",
                       normalize=args.normalize_cm)
        print(f"  ✓ confusion_{split}_ventana.png")

        # Por canción (soft voting)
        yt_s, yp_s = song_level_predictions(probs, y, song_keys)
        cm_s = sk_cm(yt_s, yp_s, labels=list(range(len(classes))))
        title = f"Matriz de confusión — {split} (canción, {len(yt_s)} canciones)"
        plot_confusion(cm_s, classes, title,
                       out_dir / f"confusion_{split}_cancion.png",
                       normalize=args.normalize_cm)
        print(f"  ✓ confusion_{split}_cancion.png")

    _save_resumen_metricas(run_dir, out_dir)

    print(f"\nListo. {len(list(out_dir.glob('*.png')))} PNGs en {out_dir}")


def _save_resumen_metricas(run_dir: Path, out_dir: Path) -> None:
    """Guarda un PNG-tabla con las métricas principales (si hay resumen.json)."""
    resumen = run_dir / "resumen.json"
    if not resumen.exists():
        return
    data = json.loads(resumen.read_text(encoding="utf-8"))
    evals = data.get("evaluations", {})
    if not evals:
        return

    rows = []
    for split, m in evals.items():
        rows.append([
            split,
            f"{m.get('window_accuracy', 0)*100:.2f}%",
            f"{m.get('song_accuracy', 0)*100:.2f}%",
            m.get("n_windows", "-"),
            m.get("n_songs", "-"),
        ])

    fig, ax = plt.subplots(figsize=(8, 2 + 0.4 * len(rows)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["split", "acc ventana", "acc canción", "n_ventanas", "n_canciones"],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.6)
    plt.title(f"Resumen — {data.get('run_tag', run_dir.name)}", pad=20)
    plt.savefig(out_dir / "resumen_metricas.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ resumen_metricas.png")


if __name__ == "__main__":
    main()
