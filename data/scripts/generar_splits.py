#!/usr/bin/env python3
"""Asigna train/test/validate por canción (70/15/15) dentro de cada banda."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "manifest"
SPLITS_DIR = ROOT / "data" / "splits"
CSV_PATH = MANIFEST_DIR / "canciones.csv"
SPLITS_PATH = SPLITS_DIR / "splits.csv"
SUMMARY_PATH = SPLITS_DIR / "resumen_splits.json"

SPLIT_FIELDS = ["band", "album", "track_id", "title", "split"]
DEFAULT_RATIOS = (0.70, 0.15, 0.15)


def assign_band(rows: list[dict], train: float, test: float, val: float, seed: int) -> list[dict]:
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_test = round(n * test)
    n_val = round(n * val)
    n_train = n - n_test - n_val

    for row, split in zip(shuffled[:n_train], ["train"] * n_train):
        row["split"] = split
    for row, split in zip(shuffled[n_train : n_train + n_test], ["test"] * n_test):
        row["split"] = split
    for row, split in zip(shuffled[n_train + n_test :], ["validate"] * n_val):
        row["split"] = split

    return shuffled


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera splits.csv por canción y banda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=DEFAULT_RATIOS[0])
    parser.add_argument("--test", type=float, default=DEFAULT_RATIOS[1])
    parser.add_argument("--val", type=float, default=DEFAULT_RATIOS[2])
    args = parser.parse_args()

    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    by_band: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_band[row["band"]].append(row)

    assigned: list[dict] = []
    summary = {"seed": args.seed, "ratios": {"train": args.train, "test": args.test, "validate": args.val}, "bands": {}}

    for band in sorted(by_band):
        band_rows = assign_band(by_band[band], args.train, args.test, args.val, args.seed)
        assigned.extend(band_rows)
        counts = defaultdict(int)
        for row in band_rows:
            counts[row["split"]] += 1
        summary["bands"][band] = dict(counts)

    assigned.sort(key=lambda r: (r["band"], int(r["track_id"])))

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    with SPLITS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        for row in assigned:
            writer.writerow({field: row[field] for field in SPLIT_FIELDS})

    totals = defaultdict(int)
    for row in assigned:
        totals[row["split"]] += 1
    summary["totals"] = dict(totals)
    summary["songs"] = len(assigned)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Splits: {SPLITS_PATH}")
    print(f"Resumen: {SUMMARY_PATH}")
    print(f"Canciones: {len(assigned)}")
    print("totales:", dict(totals))
    for band, counts in summary["bands"].items():
        print(f"  {band}: {counts}")


if __name__ == "__main__":
    main()
