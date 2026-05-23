#!/usr/bin/env python3
"""Valida suggested_url de revision y aplica las confiables a canciones.csv."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "manifest"

sys.path.insert(0, str(ROOT / "data" / "scripts"))
from completar_youtube_urls import (  # noqa: E402
    CSV_FIELDS,
    good_title_match,
    load_display_names,
    load_official_channels,
    score_result,
)

CSV_PATH = MANIFEST_DIR / "canciones.csv"
REVIEW_PATH = MANIFEST_DIR / "canciones_urls_revision.csv"
OUT_REVIEW = MANIFEST_DIR / "canciones_urls_revision_resultado.csv"
OUT_JSON = MANIFEST_DIR / "canciones_urls_validacion.json"
PROGRESS_PATH = MANIFEST_DIR / "progreso_validacion.json"

_lock = threading.Lock()


def fetch_metadata(url: str, yt_dlp: str) -> dict | None:
    proc = subprocess.run(
        [
            yt_dlp,
            "--print",
            "%(id)s|%(title)s|%(channel)s|%(channel_id)s|%(duration)s",
            url,
        ],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    parts = proc.stdout.strip().split("|", 4)
    if len(parts) != 5:
        return None
    video_id, title, channel, channel_id, duration = parts
    try:
        duration_val = float(duration) if duration not in ("NA", "None", "") else None
    except ValueError:
        duration_val = None
    return {
        "id": video_id,
        "title": title,
        "channel": channel,
        "channel_id": channel_id,
        "duration": duration_val,
        "url": url,
    }


def should_accept(score: int, reasons: list[str], notes: str) -> tuple[bool, str]:
    if "penalty:live" in reasons and "peel session" not in notes.lower():
        return False, "rechazada_live"
    if "titulo:no_match" in reasons:
        return False, "rechazada_titulo"
    if "titulo:weak_partial" in reasons:
        official = any(
            r in reasons
            for r in ("canal_oficial_banda", "canal_coincide_artista", "canal_topic")
        )
        if not official:
            return False, "rechazada_titulo_debil"
    if not good_title_match(reasons):
        return False, "rechazada_titulo"
    official = any(
        r in reasons
        for r in ("canal_oficial_banda", "canal_coincide_artista", "canal_topic")
    )
    if official and score >= 180:
        return True, "aceptada_alta"
    if official and score >= 140:
        return True, "aceptada_media"
    if score >= 200:
        return True, "aceptada_score"
    return False, "revisar_manual"


def write_progress(data: dict) -> None:
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    PROGRESS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def validate_one(
    item: dict,
    row: dict,
    display_names: dict[str, str],
    official_channels: dict[str, str],
    yt_dlp: str,
) -> dict:
    url = (item.get("suggested_url") or "").strip()
    if not url:
        return {**item, "decision": "sin_url", "motivo": "no suggested_url", "apply": False}

    meta = fetch_metadata(url, yt_dlp)
    if not meta:
        return {
            **item,
            "decision": "revisar_manual",
            "motivo": "metadata_no_disponible",
            "apply": False,
        }

    display_name = display_names.get(item["band"], item["band"])
    score, reasons = score_result(
        meta,
        display_name=display_name,
        song_title=item["title"],
        notes=row.get("notes", ""),
        known_channel_id=official_channels.get(item["band"]),
    )
    ok, decision = should_accept(score, reasons, row.get("notes", ""))
    return {
        **item,
        "verified_title": meta["title"],
        "verified_channel": meta["channel"],
        "verified_score": score,
        "decision": decision,
        "motivo": ";".join(reasons),
        "apply": ok,
        "apply_url": url,
        "apply_title": meta["title"],
        "apply_confidence": decision.replace("aceptada_", "revision_"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Escribir URLs aceptadas en canciones.csv")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--yt-dlp", default=str(ROOT / "venv" / "bin" / "yt-dlp"))
    args = parser.parse_args()

    display_names = load_display_names()
    official_channels = load_official_channels()

    canciones = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    index = {(r["band"], r["track_id"]): r for r in canciones}

    review = list(csv.DictReader(REVIEW_PATH.open(encoding="utf-8")))
    pending = []
    for item in review:
        key = (item["band"], item["track_id"])
        row = index.get(key)
        if row and not row.get("youtube_url", "").strip():
            pending.append((item, row))

    stats = {
        "aceptada_alta": 0,
        "aceptada_media": 0,
        "aceptada_score": 0,
        "rechazada_titulo": 0,
        "rechazada_titulo_debil": 0,
        "rechazada_live": 0,
        "revisar_manual": 0,
        "sin_url": 0,
    }
    resultados: list[dict] = []
    processed = 0
    total = len(pending)

    write_progress({"estado": "iniciando", "procesadas": 0, "total": total, "stats": stats})

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                validate_one, item, row, display_names, official_channels, args.yt_dlp
            ): (item, row)
            for item, row in pending
        }
        for future in as_completed(futures):
            entry = future.result()
            decision = entry.get("decision", "revisar_manual")
            bucket = decision if decision in stats else "revisar_manual"
            stats[bucket] += 1
            resultados.append(entry)
            processed += 1

            if args.apply and entry.get("apply"):
                item, row = futures[future]
                with _lock:
                    row["youtube_url"] = entry["apply_url"]
                    row["url_confidence"] = entry["apply_confidence"]
                    row["url_match_title"] = entry["apply_title"]

            if processed % 10 == 0 or processed == total:
                write_progress(
                    {
                        "estado": "corriendo",
                        "procesadas": processed,
                        "total": total,
                        "stats": stats,
                    }
                )
                print(f"  validacion {processed}/{total}", flush=True)

    if args.apply:
        with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(canciones)

    clean = []
    for entry in resultados:
        e = dict(entry)
        for k in ("apply", "apply_url", "apply_title", "apply_confidence"):
            e.pop(k, None)
        clean.append(e)

    if clean:
        fields = list(clean[0].keys())
        with OUT_REVIEW.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(clean)

    with_url = sum(1 for r in canciones if r.get("youtube_url", "").strip())
    write_progress(
        {
            "estado": "completado",
            "procesadas": processed,
            "total": total,
            "stats": stats,
            "urls_en_csv": with_url,
        }
    )
    OUT_JSON.write_text(
        json.dumps({"stats": stats, "total": len(clean), "urls_en_csv": with_url}, indent=2),
        encoding="utf-8",
    )

    print("Validacion revision")
    print(json.dumps(stats, indent=2))
    print(f"Detalle: {OUT_REVIEW}")
    print(f"URLs en canciones.csv: {with_url}/{len(clean)}")


if __name__ == "__main__":
    main()
