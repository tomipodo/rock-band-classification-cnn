#!/usr/bin/env python3
"""Descarga MP3 desde canciones.csv usando yt-dlp (paralelo por banda)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "manifest"
RAW_DIR = ROOT / "data" / "raw"
CSV_PATH = MANIFEST_DIR / "canciones.csv"
OK_LOG = MANIFEST_DIR / "canciones_descargadas.csv"
ERR_LOG = MANIFEST_DIR / "errores_descarga.csv"
PROGRESS_PATH = MANIFEST_DIR / "progreso_descarga.json"

_log_lock = threading.Lock()
_progress_lock = threading.Lock()
_progress = {"estado": "iniciando", "bandas_total": 0, "bandas_listas": 0, "ok": 0, "err": 0, "skip": 0, "mp3_total": 0}


def write_progress() -> None:
    with _progress_lock:
        data = dict(_progress)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    data["mp3_total"] = len(list(RAW_DIR.rglob("*.mp3")))
    PROGRESS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def slugify(text: str, max_len: int = 60) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:max_len] or "track"


def output_path(band: str, track_id: str, title: str) -> Path:
    return RAW_DIR / band / f"{int(track_id):03d}_{slugify(title)}.mp3"


def download(
    url: str,
    dest: Path,
    yt_dlp: str,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
    sleep_interval: float = 0,
    max_sleep_interval: float = 0,
) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_template = str(dest.with_suffix("")) + ".%(ext)s"

    cmd = [
        yt_dlp,
        "-f",
        "bestaudio/best",
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "0",
        "--no-playlist",
        "--embed-metadata",
        "--js-runtimes",
        "node",
        "--remote-components",
        "ejs:github",
        "--retries",
        "3",
        "--fragment-retries",
        "3",
        "-o",
        temp_template,
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    elif cookies_file:
        cmd.extend(["--cookies", cookies_file])
    if sleep_interval > 0:
        cmd.extend(["--sleep-interval", str(sleep_interval)])
        if max_sleep_interval > 0:
            cmd.extend(["--max-sleep-interval", str(max_sleep_interval)])
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "error desconocido").strip().splitlines()
        return False, err[-1] if err else "fallo yt-dlp"

    if dest.exists():
        return True, str(dest)

    candidates = sorted(dest.parent.glob(dest.stem + ".*"))
    for candidate in candidates:
        if candidate.suffix.lower() == ".mp3":
            if candidate != dest:
                candidate.rename(dest)
            return True, str(dest)

    return False, "no se genero el mp3"


def append_log(path: Path, fieldnames: list[str], row: dict) -> None:
    with _log_lock:
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def download_one(
    row: dict,
    yt_dlp: str,
    force: bool,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
    sleep_interval: float = 0,
    max_sleep_interval: float = 0,
) -> dict[str, int]:
    ok_fields = ["band", "track_id", "title", "youtube_url", "filepath"]
    err_fields = ["band", "track_id", "title", "youtube_url", "error"]
    stats = {"ok": 0, "err": 0, "skip": 0, "proc": 0}
    band = row["band"]
    url = (row.get("youtube_url") or "").strip()
    if not url:
        return stats

    dest = output_path(row["band"], row["track_id"], row["title"])
    if dest.exists() and not force:
        stats["skip"] = 1
        return stats

    stats["proc"] = 1
    success, message = download(
        url,
        dest,
        yt_dlp,
        cookies_from_browser=cookies_from_browser,
        cookies_file=cookies_file,
        sleep_interval=sleep_interval,
        max_sleep_interval=max_sleep_interval,
    )
    if success:
        stats["ok"] = 1
        append_log(
            OK_LOG,
            ok_fields,
            {
                "band": row["band"],
                "track_id": row["track_id"],
                "title": row["title"],
                "youtube_url": url,
                "filepath": message,
            },
        )
        print(f"OK  {band} / {row['track_id']} {row['title']}", flush=True)
    else:
        stats["err"] = 1
        append_log(
            ERR_LOG,
            err_fields,
            {
                "band": row["band"],
                "track_id": row["track_id"],
                "title": row["title"],
                "youtube_url": url,
                "error": message,
            },
        )
        print(f"ERR {band} / {row['track_id']} {row['title']}: {message}", flush=True)
    return stats


def download_band(
    band: str,
    rows: list[dict],
    yt_dlp: str,
    force: bool,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
    sleep_interval: float = 0,
    max_sleep_interval: float = 0,
) -> dict[str, int]:
    ok_fields = ["band", "track_id", "title", "youtube_url", "filepath"]
    err_fields = ["band", "track_id", "title", "youtube_url", "error"]
    stats = {"ok": 0, "err": 0, "skip": 0, "proc": 0}

    for row in rows:
        url = (row.get("youtube_url") or "").strip()
        if not url:
            continue

        dest = output_path(row["band"], row["track_id"], row["title"])
        if dest.exists() and not force:
            stats["skip"] += 1
            continue

        stats["proc"] += 1
        success, message = download(
            url,
            dest,
            yt_dlp,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
            sleep_interval=sleep_interval,
            max_sleep_interval=max_sleep_interval,
        )
        if success:
            stats["ok"] += 1
            append_log(
                OK_LOG,
                ok_fields,
                {
                    "band": row["band"],
                    "track_id": row["track_id"],
                    "title": row["title"],
                    "youtube_url": url,
                    "filepath": message,
                },
            )
            print(f"OK  {band} / {row['track_id']} {row['title']}", flush=True)
        else:
            stats["err"] += 1
            append_log(
                ERR_LOG,
                err_fields,
                {
                    "band": row["band"],
                    "track_id": row["track_id"],
                    "title": row["title"],
                    "youtube_url": url,
                    "error": message,
                },
            )
            print(f"ERR {band} / {row['track_id']} {row['title']}: {message}", flush=True)

    print(f"--- banda {band}: ok={stats['ok']} err={stats['err']} skip={stats['skip']}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga MP3 desde canciones.csv")
    parser.add_argument("--force", action="store_true", help="Re-descargar aunque exista")
    parser.add_argument("--workers", type=int, default=10, help="Descargas en paralelo")
    parser.add_argument(
        "--yt-dlp",
        default=str(ROOT / "venv" / "bin" / "yt-dlp"),
    )
    parser.add_argument(
        "--cookies-from-browser",
        metavar="BROWSER",
        help="Usar cookies del navegador (ej: chrome, safari, firefox). Debes estar logueado en YouTube.",
    )
    parser.add_argument(
        "--cookies",
        metavar="FILE",
        help="Archivo cookies.txt exportado (alternativa a --cookies-from-browser)",
    )
    parser.add_argument(
        "--sleep-interval",
        type=float,
        default=0,
        help="Pausa entre descargas en segundos (reduce deteccion de bot)",
    )
    parser.add_argument(
        "--max-sleep-interval",
        type=float,
        default=0,
        help="Pausa maxima aleatoria entre descargas",
    )
    args = parser.parse_args()

    if not Path(args.yt_dlp).exists():
        print(f"No se encontro yt-dlp en {args.yt_dlp}", file=sys.stderr)
        raise SystemExit(1)

    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    pending = [r for r in rows if (r.get("youtube_url") or "").strip()]

    totals = {"ok": 0, "err": 0, "skip": 0, "proc": 0}
    workers = max(1, args.workers)

    with _progress_lock:
        _progress.update(
            {
                "estado": "corriendo",
                "pendientes": len(pending),
                "workers": workers,
            }
        )
    write_progress()

    dl_kwargs = {
        "cookies_from_browser": args.cookies_from_browser,
        "cookies_file": args.cookies,
        "sleep_interval": args.sleep_interval,
        "max_sleep_interval": args.max_sleep_interval,
    }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_one, row, args.yt_dlp, args.force, **dl_kwargs): row
            for row in pending
        }
        for future in as_completed(futures):
            row_stats = future.result()
            for key in totals:
                totals[key] += row_stats[key]
            with _progress_lock:
                _progress["ok"] = totals["ok"]
                _progress["err"] = totals["err"]
                _progress["skip"] = totals["skip"]
                _progress["proc"] = totals["proc"]
            write_progress()

    total_mp3 = len(list(RAW_DIR.rglob("*.mp3")))
    with _progress_lock:
        _progress.update({"estado": "completado", "mp3_total": total_mp3})
    write_progress()
    print("\nResumen descarga")
    print(f"  pendientes: {len(pending)}")
    print(f"  workers: {workers}")
    print(f"  procesadas: {totals['proc']}")
    print(f"  ok: {totals['ok']}")
    print(f"  errores: {totals['err']}")
    print(f"  saltadas (ya existian): {totals['skip']}")
    print(f"  mp3 en data/raw: {total_mp3}")


if __name__ == "__main__":
    main()
