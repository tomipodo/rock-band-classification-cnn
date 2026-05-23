#!/usr/bin/env python3
import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path


ORIGEN_SPLITS = ("train", "test", "validate")
DESTINO_SPLITS = ("train2", "test2", "validate2")
RATIOS = {
    "train2": 156 / 224,
    "test2": 48 / 224,
    "validate2": 20 / 224,
}
FRAGMENT_RE = re.compile(r"_[0-9]{3}\.npy$")


def nombre_cancion(path):
    return FRAGMENT_RE.sub("", path.name)


def recolectar_fragmentos(root):
    por_banda = defaultdict(lambda: defaultdict(list))
    for split in ORIGEN_SPLITS:
        split_dir = root / split
        if not split_dir.exists():
            continue
        for band_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for npy_path in sorted(band_dir.glob("*.npy")):
                por_banda[band_dir.name][nombre_cancion(npy_path)].append(npy_path)
    return por_banda


def elegir_split(fragment_count, counts, targets):
    # Greedy: manda cada canción al split que esté más lejos de su objetivo.
    faltantes = {
        split: targets[split] - counts[split]
        for split in DESTINO_SPLITS
    }
    candidatos = sorted(
        DESTINO_SPLITS,
        key=lambda split: (faltantes[split], -counts[split]),
        reverse=True,
    )
    return candidatos[0]


def crear_split(root, seed, dry_run):
    rng = random.Random(seed)
    por_banda = recolectar_fragmentos(root)

    if not dry_run:
        for split in DESTINO_SPLITS:
            out_dir = root / split
            if out_dir.exists():
                raise SystemExit(
                    f"Ya existe {out_dir}. Borrala o movela antes de regenerar el split."
                )

    resumen = {}
    asignaciones = {}

    for banda, canciones in sorted(por_banda.items()):
        items = list(canciones.items())
        rng.shuffle(items)

        total = sum(len(paths) for _, paths in items)
        targets = {split: total * ratio for split, ratio in RATIOS.items()}
        counts = {split: 0 for split in DESTINO_SPLITS}
        song_counts = {split: 0 for split in DESTINO_SPLITS}
        asignaciones[banda] = {}

        # Procesar primero canciones largas ayuda a respetar mejor las proporciones.
        items.sort(key=lambda item: len(item[1]), reverse=True)
        for cancion, paths in items:
            split_destino = elegir_split(len(paths), counts, targets)
            counts[split_destino] += len(paths)
            song_counts[split_destino] += 1
            asignaciones[banda][cancion] = split_destino

            if not dry_run:
                out_band = root / split_destino / banda
                out_band.mkdir(parents=True, exist_ok=True)
                for path in paths:
                    shutil.copy2(path, out_band / path.name)

        resumen[banda] = {
            split: {
                "fragmentos": counts[split],
                "canciones": song_counts[split],
            }
            for split in DESTINO_SPLITS
        }

    return resumen, asignaciones


def verificar_sin_fuga(asignaciones):
    errores = []
    for banda, por_cancion in asignaciones.items():
        vistos = defaultdict(set)
        for cancion, split in por_cancion.items():
            vistos[cancion].add(split)
        for cancion, splits in vistos.items():
            if len(splits) > 1:
                errores.append((banda, cancion, sorted(splits)))
    return errores


def imprimir_resumen(resumen):
    print("Resumen por banda")
    print("banda,split,canciones,fragmentos")
    for banda, splits in resumen.items():
        for split in DESTINO_SPLITS:
            datos = splits[split]
            print(f"{banda},{split},{datos['canciones']},{datos['fragmentos']}")


def main():
    parser = argparse.ArgumentParser(
        description="Crea train2/test2/validate2 dividiendo por canción completa."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    resumen, asignaciones = crear_split(args.root, args.seed, args.dry_run)
    errores = verificar_sin_fuga(asignaciones)
    imprimir_resumen(resumen)

    if errores:
        raise SystemExit(f"Hay canciones en más de un split: {errores[:5]}")

    if args.dry_run:
        print("\nDry run: no se copiaron archivos.")
    else:
        print("\nListo: se crearon train2, test2 y validate2 sin partir canciones.")


if __name__ == "__main__":
    main()
