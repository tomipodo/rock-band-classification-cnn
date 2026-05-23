#!/usr/bin/env python3
"""Completa youtube_url en canciones.csv.

Estrategia recomendada (auto):
1. Por álbum: una búsqueda yt-dlp trae muchos temas oficiales juntos.
2. Intenta playlist real si existe (list=PL/OLAK).
3. Fallback: búsqueda por canción para lo que falte.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "manifest"
CSV_PATH = MANIFEST_DIR / "canciones.csv"
CATALOG_PATH = MANIFEST_DIR / "tracks_catalog.json"
REVIEW_PATH = MANIFEST_DIR / "canciones_urls_revision.csv"
LOG_PATH = MANIFEST_DIR / "canciones_urls_log.json"
CHANNELS_PATH = MANIFEST_DIR / "canales_oficiales.json"
PLAYLISTS_PATH = MANIFEST_DIR / "album_playlists.json"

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

HIGH_SCORE = 115
MEDIUM_SCORE = 90
ALBUM_MATCH_SCORE = 100

SKIP_ALBUMS = {
    "Non-Album Singles",
    "BBC Radio 1 Sessions",
    "Message in a Box",
    "Flexible Strategies",
    "London Calling (Singles)",
    "Nocturne (Studio Singles)",
    "Rank",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_display_names() -> dict[str, str]:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return {band: info["display_name"] for band, info in catalog["bands"].items()}


def load_official_channels() -> dict[str, str]:
    if CHANNELS_PATH.exists():
        return json.loads(CHANNELS_PATH.read_text(encoding="utf-8"))
    return {}


def save_official_channels(channels: dict[str, str]) -> None:
    CHANNELS_PATH.write_text(
        json.dumps(channels, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_playlist_cache() -> dict[str, str]:
    if PLAYLISTS_PATH.exists():
        return json.loads(PLAYLISTS_PATH.read_text(encoding="utf-8"))
    return {}


def save_playlist_cache(cache: dict[str, str]) -> None:
    PLAYLISTS_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_yt_dlp(args: list[str], yt_dlp: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [yt_dlp, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def parse_track_line(line: str) -> dict | None:
    parts = line.split("|", 4)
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
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }


def yt_dlp_search(query: str, max_results: int, yt_dlp: str) -> list[dict]:
    proc = run_yt_dlp(
        [
            f"ytsearch{max_results}:{query}",
            "--flat-playlist",
            "--print",
            "%(id)s|%(title)s|%(channel)s|%(channel_id)s|%(duration)s",
        ],
        yt_dlp,
    )
    if proc.returncode != 0:
        return []
    return [t for line in proc.stdout.splitlines() if (t := parse_track_line(line))]


def yt_dlp_expand(url: str, yt_dlp: str) -> list[dict]:
    proc = run_yt_dlp(
        [
            url,
            "--flat-playlist",
            "--print",
            "%(id)s|%(title)s|%(channel)s|%(channel_id)s|%(duration)s",
        ],
        yt_dlp,
        timeout=120,
    )
    if proc.returncode != 0:
        return []
    tracks = [t for line in proc.stdout.splitlines() if (t := parse_track_line(line))]
    # Playlist real: más de un video distinto o varias entradas.
    if len(tracks) <= 1:
        return []
    return tracks


def yt_dlp_search_json(query: str, max_results: int, yt_dlp: str) -> list[dict]:
    proc = run_yt_dlp(["-J", f"ytsearch{max_results}:{query}"], yt_dlp)
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    return list(data.get("entries") or [])


def title_match_score(norm_song: str, norm_title: str) -> tuple[int, str]:
    if not norm_song:
        return 0, "none"

    ignore_words = {
        "the", "a", "an", "and", "of", "in", "on", "at", "to", "for",
        "remastered", "2009", "2011", "2012", "2015", "2017", "2020", "2021", "2022", "2023", "2024",
        "official", "audio", "video", "mix", "stereo", "mono", "version",
        "beatles", "remaster", "topic", "mono", "remastered",
    }

    if norm_song == norm_title:
        return 60, "exact"
    if norm_song in norm_title:
        extra = norm_title.replace(norm_song, " ").strip()
        extra_words = [w for w in extra.split() if len(w) > 2 and w not in ignore_words]
        if extra_words:
            return 5, "weak_partial"
        return 45, "contains"

    song_words = [w for w in norm_song.split() if len(w) > 2]
    if not song_words:
        return 0, "none"
    matched = sum(1 for w in song_words if w in norm_title)
    ratio = matched / len(song_words)
    if ratio >= 0.95:
        return 35, "word_ratio"
    if ratio >= 0.75:
        return 15, "partial"
    return 0, "none"


def good_title_match(reasons: list[str]) -> bool:
    if any(
        r.startswith("titulo:")
        and r not in {"titulo:no_match", "titulo:weak_partial"}
        for r in reasons
    ):
        return True
    official = any(
        r in reasons
        for r in ("canal_oficial_banda", "canal_coincide_artista", "canal_topic")
    )
    return official and "titulo:weak_partial" in reasons


def score_result(
    result: dict,
    *,
    display_name: str,
    song_title: str,
    notes: str,
    known_channel_id: str | None,
) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    title = result["title"]
    norm_song = normalize(song_title)
    norm_title = normalize(title)
    norm_display = normalize(display_name)
    norm_channel = normalize(result["channel"])
    notes_lower = notes.lower()

    if known_channel_id and result["channel_id"] == known_channel_id:
        score += 130
        reasons.append("canal_oficial_banda")
    if norm_channel == norm_display or norm_display in norm_channel:
        score += 85
        reasons.append("canal_coincide_artista")
    if "topic" in norm_channel:
        score += 100
        reasons.append("canal_topic")

    title_score, title_reason = title_match_score(norm_song, norm_title)
    if title_score:
        score += title_score
        reasons.append(f"titulo:{title_reason}")
    else:
        score -= 25
        reasons.append("titulo:no_match")

    title_lower = title.lower()
    if "official audio" in title_lower:
        score += 35
        reasons.append("official_audio")
    if "remaster" in title_lower:
        score += 15
        reasons.append("remaster")

    if "peel session" in notes_lower:
        if "peel" in title_lower:
            score += 55
            reasons.append("peel_session")
        else:
            score -= 25
    elif "out-take" in notes_lower or "out take" in notes_lower:
        if any(x in title_lower for x in ("out-take", "outtake", "demo", "1978")):
            score += 25
            reasons.append("outtake")
    elif "dub version" in notes_lower and "dub" in title_lower:
        score += 20

    bad_terms = [
        "cover", "karaoke", "reaction", "tutorial", "8 bit", "8-bit", "tribute",
        "nightcore", "sped up", "slowed", "lyric video", "lyrics video",
        "fan made", "fanmade", "8d audio", "bass boosted", "guitar lesson",
        "drum cover", "piano cover", "remix 202", "full album", "side a",
        "side b", "documentary", "album review", "medley", "boxset", "vinyl lp",
    ]
    for term in bad_terms:
        if term in title_lower:
            score -= 70
            reasons.append(f"penalty:{term}")

    if "live" in title_lower and "peel session" not in notes_lower:
        score -= 45
        reasons.append("penalty:live")

    duration = result.get("duration")
    if duration is not None:
        if duration < 40:
            score -= 35
            reasons.append("penalty:corto")
        elif duration > 900:
            score -= 80
            reasons.append("penalty:compilacion_larga")
        elif 70 <= duration <= 720:
            score += 10
            reasons.append("duracion_ok")

    return score, reasons


def is_track_candidate(result: dict) -> bool:
    title = result["title"].lower()
    duration = result.get("duration")
    blocked = [
        "full album", "side a", "side b", "documentary", "review", "medley",
        "boxset", "vinyl lp", "greatest hits", "collection full",
    ]
    if any(x in title for x in blocked):
        return False
    if duration is not None and (duration < 35 or duration > 900):
        return False
    return True


def album_cache_key(band: str, album: str) -> str:
    return f"{band}::{album}"


def find_playlist_url(
    display_name: str,
    album: str,
    yt_dlp: str,
    cache: dict[str, str],
    cache_key: str,
) -> str | None:
    if cache_key in cache:
        return cache[cache_key] or None

    queries = [
        f"{display_name} {album} album playlist topic",
        f"{display_name} {album} album playlist official",
    ]
    for query in queries:
        for entry in yt_dlp_search_json(query, 6, yt_dlp):
            url = entry.get("webpage_url") or entry.get("url") or ""
            playlist_count = entry.get("playlist_count") or 0
            if ("list=PL" in url or "list=OLAK" in url) and playlist_count >= 5:
                cache[cache_key] = url
                return url
    cache[cache_key] = ""
    return None


def collect_album_pool(
    display_name: str,
    album: str,
    yt_dlp: str,
    playlist_cache: dict[str, str],
    cache_key: str,
) -> tuple[list[dict], str]:
    # 1) Playlist real si existe.
    playlist_url = find_playlist_url(display_name, album, yt_dlp, playlist_cache, cache_key)
    if playlist_url:
        playlist_tracks = [t for t in yt_dlp_expand(playlist_url, yt_dlp) if is_track_candidate(t)]
        if len(playlist_tracks) >= 3:
            return playlist_tracks, "playlist"

    # 2) Búsqueda batch por álbum (lo que mejor funciona con Topic).
    queries = [
        f"{display_name} {album} remastered 2009",
        f"{display_name} {album} remastered",
        f"{display_name} {album} official audio",
    ]
    merged: dict[str, dict] = {}
    for query in queries:
        for track in yt_dlp_search(query, 40, yt_dlp):
            if is_track_candidate(track):
                merged[track["id"]] = track
        if len(merged) >= 8:
            break
    return list(merged.values()), "album_search"


def match_album_rows(
    rows: list[dict],
    pool: list[dict],
    display_name: str,
    known_channel_id: str | None,
    min_score: int,
) -> dict[int, tuple[dict, int, list[str]]]:
    indexed_rows = list(enumerate(rows))
    pairs: list[tuple[int, int, int, dict, list[str]]] = []

    for row_idx, row in indexed_rows:
        for track in pool:
            score, reasons = score_result(
                track,
                display_name=display_name,
                song_title=row["title"],
                notes=row.get("notes", ""),
                known_channel_id=known_channel_id,
            )
            if score >= min_score and good_title_match(reasons):
                pairs.append((score, row_idx, track["id"], track, reasons))

    pairs.sort(key=lambda x: x[0], reverse=True)
    used_rows: set[int] = set()
    used_videos: set[str] = set()
    matches: dict[int, tuple[dict, int, list[str]]] = {}

    for score, row_idx, video_id, track, reasons in pairs:
        if row_idx in used_rows or video_id in used_videos:
            continue
        used_rows.add(row_idx)
        used_videos.add(video_id)
        matches[row_idx] = (track, score, reasons)

    return matches


def assign_row(row: dict, track: dict, confidence: str) -> None:
    row["youtube_url"] = track["url"]
    row["url_confidence"] = confidence
    row["url_match_title"] = track["title"]


def pick_best_song_search(
    results: list[dict],
    *,
    display_name: str,
    song_title: str,
    notes: str,
    known_channel_id: str | None,
) -> tuple[dict | None, int, list[str]]:
    best = None
    best_score = -999
    best_reasons: list[str] = []
    for result in results:
        score, reasons = score_result(
            result,
            display_name=display_name,
            song_title=song_title,
            notes=notes,
            known_channel_id=known_channel_id,
        )
        if score > best_score:
            best = result
            best_score = score
            best_reasons = reasons
    return best, best_score, best_reasons


def read_rows() -> list[dict]:
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.setdefault("url_confidence", "")
        row.setdefault("url_match_title", "")
    return rows


def write_rows(rows: list[dict]) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_review(review_rows: list[dict]) -> None:
    fields = [
        "band", "album", "track_id", "title", "search_query",
        "suggested_url", "suggested_title", "suggested_channel",
        "score", "status", "reasons",
    ]
    with REVIEW_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(review_rows)


def needs_processing(row: dict, force: bool) -> bool:
    if force:
        return True
    if not row.get("youtube_url", "").strip():
        return True
    return row.get("url_confidence", "") in {"pendiente", "media", ""}


def main() -> None:
    parser = argparse.ArgumentParser(description="Completa youtube_url en canciones.csv")
    parser.add_argument(
        "--modo",
        choices=("auto", "album", "cancion"),
        default="auto",
        help="auto=album+cancion, album=solo por álbum, cancion=solo por tema",
    )
    parser.add_argument("--force", action="store_true", help="Rebuscar aunque ya haya URL")
    parser.add_argument("--sleep", type=float, default=0.25, help="Pausa entre álbumes/búsquedas")
    parser.add_argument(
        "--yt-dlp",
        default=str(ROOT / "venv" / "bin" / "yt-dlp"),
        help="Ruta a yt-dlp",
    )
    args = parser.parse_args()

    yt_dlp = args.yt_dlp
    if not Path(yt_dlp).exists():
        print(f"No se encontró yt-dlp en {yt_dlp}", file=sys.stderr)
        raise SystemExit(1)

    display_names = load_display_names()
    official_channels = load_official_channels()
    playlist_cache = load_playlist_cache()
    rows = read_rows()
    review_rows: list[dict] = []
    log: list[dict] = []

    stats = defaultdict(int)

    if args.modo in {"auto", "album"}:
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in rows:
            if needs_processing(row, args.force):
                groups[(row["band"], row["album"])].append(row)

        for (band, album), group_rows in sorted(groups.items()):
            display_name = display_names.get(band, band)
            known_channel = official_channels.get(band)
            cache_key = album_cache_key(band, album)

            if album in SKIP_ALBUMS:
                stats["albumes_saltados"] += 1
                continue

            pool, source = collect_album_pool(
                display_name, album, yt_dlp, playlist_cache, cache_key
            )
            matches = match_album_rows(
                group_rows,
                pool,
                display_name,
                known_channel,
                min_score=ALBUM_MATCH_SCORE,
            )

            for idx, row in enumerate(group_rows):
                if idx in matches:
                    track, score, reasons = matches[idx]
                    assign_row(row, track, "alta_album")
                    stats["album_ok"] += 1
                    if not known_channel and normalize(track["channel"]) == normalize(display_name):
                        official_channels[band] = track["channel_id"]
                    log.append(
                        {
                            "band": band,
                            "album": album,
                            "title": row["title"],
                            "status": f"album:{source}",
                            "score": score,
                            "url": track["url"],
                        }
                    )
                elif args.modo == "album":
                    review_rows.append(
                        {
                            "band": band,
                            "album": album,
                            "track_id": row["track_id"],
                            "title": row["title"],
                            "search_query": f"{display_name} {album}",
                            "suggested_url": "",
                            "suggested_title": "",
                            "suggested_channel": "",
                            "score": "",
                            "status": "pendiente_album",
                            "reasons": f"pool={len(pool)} source={source}",
                        }
                    )

            write_rows(rows)
            save_official_channels(official_channels)
            save_playlist_cache(playlist_cache)
            stats["albumes_procesados"] += 1
            print(
                f"  album {band} / {album}: {len(matches)}/{len(group_rows)} "
                f"(pool={len(pool)}, source={source})",
                flush=True,
            )
            time.sleep(args.sleep)

    if args.modo in {"auto", "cancion"}:
        for row in rows:
            if not needs_processing(row, args.force):
                continue

            band = row["band"]
            display_name = display_names.get(band, band)
            query = row.get("search_query") or f"{display_name} {row['title']} official audio"
            known_channel = official_channels.get(band)

            results = yt_dlp_search(query, 6, yt_dlp)
            best, score, reasons = pick_best_song_search(
                results,
                display_name=display_name,
                song_title=row["title"],
                notes=row.get("notes", ""),
                known_channel_id=known_channel,
            )

            has_match = good_title_match(reasons)
            if best and score >= HIGH_SCORE and has_match:
                assign_row(row, best, "alta")
                stats["cancion_alta"] += 1
                status = "auto_alta"
            elif best and score >= MEDIUM_SCORE and has_match:
                assign_row(row, best, "media")
                stats["cancion_media"] += 1
                status = "auto_media"
            else:
                row["url_confidence"] = "pendiente"
                row["url_match_title"] = best["title"] if best else ""
                stats["pendientes"] += 1
                status = "pendiente"
                review_rows.append(
                    {
                        "band": band,
                        "album": row["album"],
                        "track_id": row["track_id"],
                        "title": row["title"],
                        "search_query": query,
                        "suggested_url": best["url"] if best else "",
                        "suggested_title": best["title"] if best else "",
                        "suggested_channel": best["channel"] if best else "",
                        "score": score if best else "",
                        "status": status,
                        "reasons": ";".join(reasons) if best else "",
                    }
                )

            if best and status.startswith("auto") and not known_channel:
                if normalize(best["channel"]) == normalize(display_name):
                    official_channels[band] = best["channel_id"]

            if stats["cancion_alta"] + stats["cancion_media"] + stats["pendientes"]:
                if (stats["cancion_alta"] + stats["cancion_media"] + stats["pendientes"]) % 25 == 0:
                    write_rows(rows)

            time.sleep(args.sleep)

    write_rows(rows)
    write_review([r for r in review_rows if r.get("status", "").startswith("pendiente")])
    save_official_channels(official_channels)
    save_playlist_cache(playlist_cache)
    LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    total_urls = sum(1 for r in rows if r.get("youtube_url", "").strip())
    print("\nResumen")
    for key in sorted(stats):
        print(f"  {key}: {stats[key]}")
    print(f"  total_urls: {total_urls}/{len(rows)}")
    print(f"  revision: {REVIEW_PATH}")


if __name__ == "__main__":
    main()
