#!/usr/bin/env python3
"""Genera data/manifest/canciones.csv desde el catálogo curado."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "manifest"
CATALOG_PATH = MANIFEST_DIR / "tracks_catalog.json"
SUPPLEMENT_PATH = MANIFEST_DIR / "tracks_supplement.json"
CSV_PATH = MANIFEST_DIR / "canciones.csv"
SUMMARY_PATH = MANIFEST_DIR / "resumen_catalogo.json"

TARGET = 80
CSV_FIELDS = [
    "band",
    "album",
    "track_id",
    "title",
    "youtube_url",
    "search_query",
    "notes",
    "url_confidence",
    "url_match_title",
]


def normalize_title(title: str) -> str:
    text = unicodedata.normalize("NFKD", title)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_search_query(display_name: str, title: str) -> str:
    return f"{display_name} {title} official audio"


def collect_unique_tracks(catalog: dict, supplement: dict | None = None) -> dict[str, list[dict]]:
    collected: dict[str, list[dict]] = {}

    for band, info in catalog["bands"].items():
        seen: set[str] = set()
        rows: list[dict] = []

        for album in info["albums"]:
            album_name = album["name"]
            for title in album["tracks"]:
                key = normalize_title(title)
                if not key or key in seen:
                    continue
                seen.add(key)
                rows.append({"album": album_name, "title": title})

        if supplement and band in supplement:
            for item in supplement[band]:
                title = item["title"]
                key = normalize_title(title)
                if not key or key in seen:
                    continue
                seen.add(key)
                rows.append({"album": item["album"], "title": title})

        collected[band] = rows

    return collected


def trim_or_pad(
    rows: list[dict],
    band: str,
    target: int,
    use_all_available: bool,
) -> tuple[list[dict], dict]:
    status = {"band": band, "available_unique": len(rows), "target": target}

    if use_all_available:
        status["action"] = "all_available"
        status["final_count"] = len(rows)
        return rows, status

    if len(rows) >= target:
        status["action"] = "trim"
        status["final_count"] = target
        return rows[:target], status

    status["action"] = "missing"
    status["final_count"] = len(rows)
    status["missing"] = target - len(rows)
    return rows, status


def default_notes(album: str, title: str) -> str:
    if album in {
        "Flexible Strategies",
        "Message in a Box",
        "Non-Album Singles",
        "Brimstone and Treacle",
        "The World Won't Listen",
        "Louder Than Bombs",
    }:
        return "Single, B-side o rareza oficial."
    return ""


def load_existing_urls() -> dict[tuple[str, str], dict[str, str]]:
    if not CSV_PATH.exists():
        return {}

    preserved: dict[tuple[str, str], dict[str, str]] = {}
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["band"], normalize_title(row["title"]))
            if row.get("youtube_url"):
                preserved[key] = {
                    "youtube_url": row["youtube_url"],
                    "url_confidence": row.get("url_confidence", ""),
                    "url_match_title": row.get("url_match_title", ""),
                }
    return preserved


def write_csv(
    rows_by_band: dict[str, list[dict]],
    catalog: dict,
    preserved_urls: dict[tuple[str, str], dict[str, str]],
) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for band in sorted(rows_by_band):
            display_name = catalog["bands"][band]["display_name"]
            for idx, row in enumerate(rows_by_band[band], start=1):
                notes = row.get("notes") or default_notes(row["album"], row["title"])
                preserved = preserved_urls.get((band, normalize_title(row["title"])), {})
                writer.writerow(
                    {
                        "band": band,
                        "album": row["album"],
                        "track_id": idx,
                        "title": row["title"],
                        "youtube_url": preserved.get("youtube_url", ""),
                        "search_query": build_search_query(display_name, row["title"]),
                        "notes": notes,
                        "url_confidence": preserved.get("url_confidence", ""),
                        "url_match_title": preserved.get("url_match_title", ""),
                    }
                )


def main() -> None:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    supplement = (
        json.loads(SUPPLEMENT_PATH.read_text(encoding="utf-8"))
        if SUPPLEMENT_PATH.exists()
        else None
    )
    target = catalog.get("target_songs_per_band", TARGET)
    use_all_for = set(catalog.get("use_all_available_for", []))
    preserved_urls = load_existing_urls()

    unique_by_band = collect_unique_tracks(catalog, supplement)
    final_rows: dict[str, list[dict]] = {}
    summary = []
    missing_bands = []

    for band in sorted(unique_by_band):
        rows, status = trim_or_pad(
            unique_by_band[band],
            band,
            target,
            band in use_all_for,
        )
        final_rows[band] = rows
        summary.append(status)
        if status["action"] == "missing":
            missing_bands.append(status)

    if missing_bands:
        print("ERROR: estas bandas no alcanzan el objetivo:")
        for item in missing_bands:
            print(
                f"  - {item['band']}: {item['available_unique']} disponibles, "
                f"faltan {item['missing']}"
            )
        raise SystemExit(1)

    write_csv(final_rows, catalog, preserved_urls)

    report = {
        "target_songs_per_band": target,
        "use_all_available_for": sorted(use_all_for),
        "total_rows": sum(len(v) for v in final_rows.values()),
        "bands": summary,
        "csv_path": str(CSV_PATH.relative_to(ROOT)),
    }
    SUMMARY_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    restored = sum(
        1
        for band, rows in final_rows.items()
        for row in rows
        if preserved_urls.get((band, normalize_title(row["title"])), {}).get("youtube_url")
    )

    print(f"CSV generado: {CSV_PATH}")
    print(f"Resumen: {SUMMARY_PATH}")
    print(f"Total filas: {report['total_rows']}")
    print(f"URLs preservadas: {restored}/{report['total_rows']}")
    print()
    print("band,available,final,action")
    for item in summary:
        print(
            f"{item['band']},{item['available_unique']},{item['final_count']},"
            f"{item['action']}"
        )


if __name__ == "__main__":
    main()
