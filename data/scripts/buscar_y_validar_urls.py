#!/usr/bin/env python3
"""Busca URLs de YouTube para canciones pendientes, valida y reintenta alternativas."""

from __future__ import annotations

import argparse
import csv
import json
import re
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
    ALBUM_MATCH_SCORE,
    CSV_FIELDS,
    collect_album_pool,
    good_title_match,
    load_display_names,
    load_official_channels,
    load_playlist_cache,
    match_album_rows,
    parse_track_line,
    save_official_channels,
    save_playlist_cache,
    score_result,
)

CSV_PATH = MANIFEST_DIR / "canciones.csv"
REVIEW_PATH = MANIFEST_DIR / "canciones_urls_revision.csv"
LOG_PATH = MANIFEST_DIR / "canciones_urls_busqueda_log.json"
PROGRESS_PATH = MANIFEST_DIR / "progreso_busqueda_urls.json"
COOKIES_PATH = MANIFEST_DIR / "cookies.txt"

_csv_lock = threading.Lock()
_progress_lock = threading.Lock()
_progress: dict = {}


def yt_dlp_extra_args(cookies_file: str | None) -> list[str]:
    args = ["--js-runtimes", "node", "--remote-components", "ejs:github"]
    if cookies_file and Path(cookies_file).exists():
        args.extend(["--cookies", cookies_file])
    return args


def run_yt_dlp(args: list[str], yt_dlp: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [yt_dlp, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def fetch_metadata(url: str, yt_dlp: str, cookies_file: str | None) -> dict | None:
    proc = run_yt_dlp(
        [
            *yt_dlp_extra_args(cookies_file),
            "--print",
            "%(id)s|%(title)s|%(channel)s|%(channel_id)s|%(duration)s",
            url,
        ],
        yt_dlp,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return parse_track_line(proc.stdout.strip().splitlines()[-1])


def clean_title(title: str) -> str:
    return re.sub(r"^['\"]+|['\"]+$", "", title).strip()


def build_queries(row: dict, display_name: str, *, profundo: bool = False) -> list[str]:
    title = row["title"]
    clean = clean_title(title)
    album = row["album"]
    notes = (row.get("notes") or "").lower()
    queries = [
        row.get("search_query") or "",
        f'{display_name} "{clean}" official audio',
        f"{display_name} {clean} official audio",
        f"{display_name} {clean} remaster",
        f"{display_name} {clean} topic",
        f"{display_name} {album} {clean}",
        f"{display_name} - {clean}",
        f"{display_name} {clean}",
    ]
    if profundo:
        queries.extend(
            [
                f"{display_name} - {clean} (Official Audio)",
                f"{display_name} - {clean} (Remastered)",
                f"{display_name} {clean} audio",
                f"{display_name} {album} {clean} remastered",
                f"{clean} {display_name}",
                f"{display_name} {album} official audio",
            ]
        )
        if "peel session" in notes:
            queries.append(f"{display_name} {clean} peel session")
        if "out-take" in notes or "out take" in notes:
            queries.append(f"{display_name} {clean} outtake")
        if "dub version" in notes:
            queries.append(f"{display_name} {clean} dub")
    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        q = q.strip()
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def is_official(reasons: list[str]) -> bool:
    return any(
        r in reasons
        for r in ("canal_oficial_banda", "canal_coincide_artista", "canal_topic")
    )


def should_accept(
    score: int, reasons: list[str], notes: str, *, profundo: bool = False
) -> tuple[bool, str]:
    notes_lower = notes.lower()
    if "penalty:live" in reasons and "peel session" not in notes_lower:
        return False, "rechazada_live"
    if "titulo:no_match" in reasons:
        return False, "rechazada_titulo"
    if "titulo:weak_partial" in reasons and not is_official(reasons):
        return False, "rechazada_titulo_debil"
    if not good_title_match(reasons):
        return False, "rechazada_titulo"

    official = is_official(reasons)
    min_official = 95 if profundo else 140
    if official and score >= min_official:
        return True, "aceptada_alta"
    if profundo and official and "titulo:exact" in reasons and score >= 70:
        return True, "aceptada_alta"
    if score >= 200:
        return True, "aceptada_score"
    return False, "revisar_manual"


def search_candidates(
    queries: list[str],
    *,
    display_name: str,
    song_title: str,
    notes: str,
    known_channel_id: str | None,
    yt_dlp: str,
    cookies_file: str | None,
    max_per_query: int,
) -> list[tuple[dict, int, list[str], str]]:
    seen_ids: set[str] = set()
    ranked: list[tuple[dict, int, list[str], str]] = []

    for query in queries:
        proc = run_yt_dlp(
            [
                *yt_dlp_extra_args(cookies_file),
                f"ytsearch{max_per_query}:{query}",
                "--flat-playlist",
                "--print",
                "%(id)s|%(title)s|%(channel)s|%(channel_id)s|%(duration)s",
            ],
            yt_dlp,
        )
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            track = parse_track_line(line)
            if not track or track["id"] in seen_ids:
                continue
            seen_ids.add(track["id"])
            score, reasons = score_result(
                track,
                display_name=display_name,
                song_title=song_title,
                notes=notes,
                known_channel_id=known_channel_id,
            )
            ranked.append((track, score, reasons, query))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def try_album_match(
    row: dict,
    *,
    display_name: str,
    known_channel: str | None,
    yt_dlp: str,
    playlist_cache: dict[str, str],
) -> dict | None:
    album = row["album"]
    cache_key = f"{row['band']}::{album}"
    pool, _source = collect_album_pool(display_name, album, yt_dlp, playlist_cache, cache_key)
    if not pool:
        return None
    matches = match_album_rows(
        [row],
        pool,
        display_name,
        known_channel,
        min_score=ALBUM_MATCH_SCORE,
    )
    if 0 not in matches:
        return None
    track, score, reasons = matches[0]
    return {"track": track, "score": score, "reasons": reasons, "query": f"album:{album}"}


def process_row(
    row: dict,
    *,
    display_names: dict[str, str],
    official_channels: dict[str, str],
    yt_dlp: str,
    cookies_file: str | None,
    max_per_query: int,
    top_verify: int,
    profundo: bool = False,
    playlist_cache: dict[str, str] | None = None,
) -> dict:
    band = row["band"]
    display_name = display_names.get(band, band)
    known_channel = official_channels.get(band)
    queries = build_queries(row, display_name, profundo=profundo)

    candidates = search_candidates(
        queries,
        display_name=display_name,
        song_title=row["title"],
        notes=row.get("notes", ""),
        known_channel_id=known_channel,
        yt_dlp=yt_dlp,
        cookies_file=cookies_file,
        max_per_query=max_per_query,
    )

    if profundo and playlist_cache is not None:
        album_hit = try_album_match(
            row,
            display_name=display_name,
            known_channel=known_channel,
            yt_dlp=yt_dlp,
            playlist_cache=playlist_cache,
        )
        if album_hit:
            track = album_hit["track"]
            candidates = [
                (track, album_hit["score"], album_hit["reasons"], album_hit["query"]),
                *[
                    c
                    for c in candidates
                    if c[0]["id"] != track["id"]
                ],
            ]

    best_fail: dict | None = None
    for track, flat_score, flat_reasons, query in candidates[:top_verify]:
        meta = fetch_metadata(track["url"], yt_dlp, cookies_file) or track
        score, reasons = score_result(
            meta,
            display_name=display_name,
            song_title=row["title"],
            notes=row.get("notes", ""),
            known_channel_id=known_channel,
        )
        ok, decision = should_accept(
            score, reasons, row.get("notes", ""), profundo=profundo
        )
        if ok:
            return {
                "band": band,
                "track_id": row["track_id"],
                "title": row["title"],
                "album": row["album"],
                "status": decision,
                "url": meta["url"],
                "match_title": meta["title"],
                "channel": meta["channel"],
                "score": score,
                "query": query,
                "reasons": ";".join(reasons),
                "applied": True,
            }
        if best_fail is None or score > best_fail.get("score", -999):
            best_fail = {
                "band": band,
                "track_id": row["track_id"],
                "title": row["title"],
                "album": row["album"],
                "status": decision,
                "url": meta["url"],
                "match_title": meta["title"],
                "channel": meta["channel"],
                "score": score,
                "query": query,
                "reasons": ";".join(reasons),
                "applied": False,
            }

    if best_fail:
        return best_fail
    return {
        "band": band,
        "track_id": row["track_id"],
        "title": row["title"],
        "album": row["album"],
        "status": "sin_resultados",
        "url": "",
        "match_title": "",
        "channel": "",
        "score": "",
        "query": queries[0] if queries else "",
        "reasons": "",
        "applied": False,
    }


def write_progress(extra: dict | None = None) -> None:
    with _progress_lock:
        data = dict(_progress)
    if extra:
        data.update(extra)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    data["urls_en_csv"] = sum(
        1
        for r in csv.DictReader(CSV_PATH.open(encoding="utf-8"))
        if r.get("youtube_url", "").strip()
    )
    PROGRESS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(rows: list[dict]) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Busca y valida URLs pendientes")
    parser.add_argument("--apply", action="store_true", help="Escribir URLs aceptadas en canciones.csv")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-per-query", type=int, default=12)
    parser.add_argument("--top-verify", type=int, default=8, help="Candidatos a verificar por cancion")
    parser.add_argument(
        "--profundo",
        action="store_true",
        help="Busqueda exhaustiva: mas queries, album pool, umbrales mas flexibles",
    )
    parser.add_argument("--sleep", type=float, default=0.3)
    parser.add_argument("--yt-dlp", default=str(ROOT / "venv" / "bin" / "yt-dlp"))
    parser.add_argument("--cookies", default=str(COOKIES_PATH))
    args = parser.parse_args()

    cookies_file = args.cookies if Path(args.cookies).exists() else None
    if not cookies_file:
        print("Aviso: sin cookies.txt, YouTube puede bloquear busquedas", file=sys.stderr)

    if args.profundo:
        args.max_per_query = max(args.max_per_query, 25)
        args.top_verify = max(args.top_verify, 25)
        print(
            f"Modo profundo: max_per_query={args.max_per_query}, top_verify={args.top_verify}",
            flush=True,
        )

    display_names = load_display_names()
    official_channels = load_official_channels()
    playlist_cache = load_playlist_cache() if args.profundo else {}
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    index = {(r["band"], r["track_id"]): r for r in rows}

    pending = [r for r in rows if not r.get("youtube_url", "").strip()]
    stats = {
        "aceptada_alta": 0,
        "aceptada_score": 0,
        "rechazada_titulo": 0,
        "rechazada_titulo_debil": 0,
        "rechazada_live": 0,
        "revisar_manual": 0,
        "sin_resultados": 0,
    }
    log: list[dict] = []
    review_rows: list[dict] = []
    processed = 0
    total = len(pending)

    with _progress_lock:
        _progress.update(
            {
                "estado": "corriendo",
                "procesadas": 0,
                "total": total,
                "stats": stats,
                "workers": args.workers,
                "modo": "profundo" if args.profundo else "normal",
            }
        )
    write_progress()

    def handle_result(result: dict) -> None:
        nonlocal processed
        key = (result["band"], result["track_id"])
        row = index.get(key)
        if not row:
            return

        status = result.get("status", "revisar_manual")
        bucket = status if status in stats else "revisar_manual"
        stats[bucket] += 1

        if args.apply and result.get("applied"):
            with _csv_lock:
                row["youtube_url"] = result["url"]
                row["url_confidence"] = status.replace("aceptada_", "busqueda_")
                row["url_match_title"] = result["match_title"]
                if not official_channels.get(result["band"]) and result.get("channel"):
                    meta = fetch_metadata(result["url"], args.yt_dlp, cookies_file)
                    if meta and meta.get("channel_id"):
                        official_channels[result["band"]] = meta["channel_id"]
                write_csv(rows)
        elif not result.get("applied") and result.get("url"):
            review_rows.append(
                {
                    "band": result["band"],
                    "album": result["album"],
                    "track_id": result["track_id"],
                    "title": result["title"],
                    "search_query": result.get("query", ""),
                    "suggested_url": result.get("url", ""),
                    "suggested_title": result.get("match_title", ""),
                    "suggested_channel": result.get("channel", ""),
                    "score": result.get("score", ""),
                    "status": status,
                    "reasons": result.get("reasons", ""),
                }
            )

        log.append(result)
        processed += 1
        print(
            f"{'OK' if result.get('applied') else '??'} "
            f"{result['band']} / {result['track_id']} {result['title']} -> {status}",
            flush=True,
        )

        if processed % 5 == 0 or processed == total:
            if args.apply:
                with _csv_lock:
                    write_csv(rows)
                    save_official_channels(official_channels)
            with _progress_lock:
                _progress["procesadas"] = processed
                _progress["stats"] = dict(stats)
            write_progress()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                process_row,
                row,
                display_names=display_names,
                official_channels=official_channels,
                yt_dlp=args.yt_dlp,
                cookies_file=cookies_file,
                max_per_query=args.max_per_query,
                top_verify=args.top_verify,
                profundo=args.profundo,
                playlist_cache=playlist_cache if args.profundo else None,
            ): row
            for row in pending
        }
        for future in as_completed(futures):
            try:
                handle_result(future.result())
            except Exception as exc:
                row = futures[future]
                handle_result(
                    {
                        "band": row["band"],
                        "track_id": row["track_id"],
                        "title": row["title"],
                        "album": row["album"],
                        "status": "sin_resultados",
                        "url": "",
                        "match_title": "",
                        "channel": "",
                        "score": "",
                        "query": "",
                        "reasons": str(exc),
                        "applied": False,
                    }
                )
            time.sleep(args.sleep)

    if args.apply:
        write_csv(rows)
        save_official_channels(official_channels)
    if args.profundo:
        save_playlist_cache(playlist_cache)

    if review_rows:
        fields = list(review_rows[0].keys())
        with REVIEW_PATH.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(review_rows)

    LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    with _progress_lock:
        _progress["estado"] = "completado"
        _progress["procesadas"] = processed
        _progress["stats"] = dict(stats)
    write_progress()

    with_url = sum(1 for r in rows if r.get("youtube_url", "").strip())
    print("\nResumen busqueda")
    print(json.dumps(stats, indent=2))
    print(f"URLs en canciones.csv: {with_url}/{len(rows)}")
    print(f"Revision manual: {REVIEW_PATH} ({len(review_rows)} filas)")
    print(f"Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
