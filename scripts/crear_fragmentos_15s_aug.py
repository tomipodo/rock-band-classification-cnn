#!/usr/bin/env python3
import argparse
import random
import shutil
from pathlib import Path

import numpy as np


INPUT_SPLITS = {
    "train2": "train15",
    "test2": "test15",
    "validate2": "validate15",
}


def cortar_en_ventanas(spec, ventanas):
    alto, ancho = spec.shape
    ancho_ventana = ancho // ventanas
    segmentos = []
    for i in range(ventanas):
        inicio = i * ancho_ventana
        fin = inicio + ancho_ventana
        segmentos.append(spec[:, inicio:fin])
    return segmentos


def augmentar_suave(spec, rng):
    aug = spec.copy()

    # Cambio leve de ganancia en escala dB.
    aug = aug + rng.uniform(-2.0, 2.0)

    # Máscara temporal chica, estilo SpecAugment.
    max_time = max(1, int(aug.shape[1] * 0.04))
    time_width = rng.randint(0, max_time)
    if time_width > 0:
        start = rng.randint(0, aug.shape[1] - time_width)
        aug[:, start : start + time_width] = -80.0

    # Máscara frecuencial chica.
    max_freq = max(1, int(aug.shape[0] * 0.06))
    freq_width = rng.randint(0, max_freq)
    if freq_width > 0:
        start = rng.randint(0, aug.shape[0] - freq_width)
        aug[start : start + freq_width, :] = -80.0

    return np.clip(aug, -80.0, 0.0).astype("float32")


def crear_dataset(root, ventanas, augmentations, seed, dry_run):
    rng = random.Random(seed)

    if not dry_run:
        for output_split in INPUT_SPLITS.values():
            output_dir = root / output_split
            if output_dir.exists():
                raise SystemExit(
                    f"Ya existe {output_dir}. Borrala o movela antes de regenerar."
                )

    resumen = {}
    for input_split, output_split in INPUT_SPLITS.items():
        input_dir = root / input_split
        output_dir = root / output_split
        if not input_dir.exists():
            raise SystemExit(f"No existe {input_dir}")

        total_base = 0
        total_aug = 0
        for band_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
            out_band_dir = output_dir / band_dir.name
            if not dry_run:
                out_band_dir.mkdir(parents=True, exist_ok=True)

            for npy_path in sorted(band_dir.glob("*.npy")):
                spec = np.load(npy_path).astype("float32")
                if spec.ndim != 2:
                    raise SystemExit(f"Shape no esperado en {npy_path}: {spec.shape}")

                for idx, segmento in enumerate(cortar_en_ventanas(spec, ventanas)):
                    base_name = f"{npy_path.stem}_15s{idx:02d}.npy"
                    total_base += 1
                    if not dry_run:
                        np.save(out_band_dir / base_name, segmento.astype("float32"))

                    if input_split == "train2":
                        for aug_idx in range(augmentations):
                            aug_name = f"{npy_path.stem}_15s{idx:02d}_aug{aug_idx + 1:02d}.npy"
                            total_aug += 1
                            if not dry_run:
                                np.save(out_band_dir / aug_name, augmentar_suave(segmento, rng))

        resumen[output_split] = {"base": total_base, "aug": total_aug}

    return resumen


def main():
    parser = argparse.ArgumentParser(
        description="Crea train15/test15/validate15 desde train2/test2/validate2."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--ventanas",
        type=int,
        default=2,
        help="Cantidad de ventanas por espectrograma de 30s. 2 equivale a 15s.",
    )
    parser.add_argument(
        "--augmentations",
        type=int,
        default=1,
        help="Copias aumentadas por fragmento de train15.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    resumen = crear_dataset(
        root=args.root,
        ventanas=args.ventanas,
        augmentations=args.augmentations,
        seed=args.seed,
        dry_run=args.dry_run,
    )

    print("split,fragmentos_base,fragmentos_aug,total")
    for split, datos in resumen.items():
        total = datos["base"] + datos["aug"]
        print(f"{split},{datos['base']},{datos['aug']},{total}")

    if args.dry_run:
        print("\nDry run: no se copiaron archivos.")
    else:
        print("\nListo: se crearon train15, test15 y validate15.")


if __name__ == "__main__":
    main()
