"""Поиск роликов-кандидатов на YouTube через yt-dlp (нужен доступ к YouTube — VPN).

Собирает кандидатов в data/youtube_candidates.csv (query, youtube_id, url, duration_sec,
title, channel, views) — по запросам, нацеленным на разные погодные условия: снег, дождь,
туман, ночь, сумерки, шторм, брызги/пыль. Затем отобранные ролики скачиваются yt-dlp
и проверяются как обычно: preview_videos.py / extract_frames.py / screen_world.py.

Примеры:
    python scripts/search_youtube.py                          # все запросы по умолчанию
    python scripts/search_youtube.py --queries "helicopter landing snow" --limit 15
    python scripts/search_youtube.py --limit 10 --min-dur 20 --max-dur 600
    python scripts/search_youtube.py --list                   # показать уже найденное

Зависит только от tools/yt-dlp.exe (Python-пакет yt_dlp в .venv не нужен).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YTDLP = ROOT / "tools" / "yt-dlp.exe"
OUT_CSV = ROOT / "data" / "youtube_candidates.csv"
FIELDS = ["query", "youtube_id", "url", "duration_sec", "title", "channel", "views"]

DEFAULT_QUERIES = [
    # снег / зима
    "helicopter landing ship snow",
    "SH-60 landing snow deck",
    "helicopter deck landing winter",
    "вертолет посадка на палубу снег",
    "палубный вертолет снег посадка",
    # дождь / туман / низкая облачность
    "helicopter landing ship rain",
    "helicopter deck landing rain",
    "helicopter landing fog",
    "вертолет посадка на палубу дождь",
    # шторм / сильный ветер / брызги
    "helicopter landing rough sea",
    "helicopter landing heavy seas",
    "helicopter landing storm deck",
    "seahawk landing rough seas",
    "вертолет посадка шторм палуба",
    # ночь / сумерки
    "helicopter landing ship night",
    "helicopter night deck landing",
    "night helicopter operations ship deck",
    "вертолет ночью посадка на палубу",
    # палуба/корабль: другие типы вертолётов и ракурсы
    "SH-60 deck landing",
    "MH-60 landing destroyer",
    "NH90 frigate landing",
    "AW101 deck landing",
    "Lynx helicopter deck landing",
    "Mi-8 ship deck landing",
    "Ka-27 deck landing",
    "CH-53 landing ship deck",
    "helicopter landing carrier deck",
]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def search(query: str, limit: int = 15, timeout: int = 90) -> list[dict]:
    """Поиск через `yt-dlp ytsearchN:`; возвращает список записей (dict)."""
    if not YTDLP.exists():
        raise RuntimeError(f"нет {YTDLP}")
    cmd = [str(YTDLP), "--flat-playlist", "--dump-single-json", "--no-warnings",
           "--socket-timeout", "20", f"ytsearch{limit}:{query}"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError("yt-dlp: таймаут (нет доступа к YouTube?)")
    out = p.stdout or b""
    if p.returncode != 0 and not out.strip():
        err = (p.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError("yt-dlp: " + (" | ".join(err[-2:]) if err else f"код {p.returncode}"))
    try:
        data = json.loads(out.decode("utf-8", "replace"))
    except Exception as e:
        err = (p.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"yt-dlp: не разобрать JSON ({e}): " + (" | ".join(err[-2:]) if err else ""))
    return list(data.get("entries") or [])


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=12, help="результатов на запрос")
    ap.add_argument("--min-dur", type=int, default=20)
    ap.add_argument("--max-dur", type=int, default=600)
    ap.add_argument("--out", default=str(OUT_CSV))
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--list", action="store_true", help="показать уже найденных кандидатов")
    args = ap.parse_args()

    out = Path(args.out)
    rows = []
    seen: set[str] = set()
    if out.exists():
        with out.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            seen = {r["youtube_id"] for r in rows}

    if args.list:
        print(f"Кандидатов в {out}: {len(rows)}")
        for r in sorted(rows, key=lambda x: x.get("query", "")):
            d = r.get("duration_sec", "")
            print(f"  [{r['youtube_id']}] {str(d):>5}с  {r.get('query', '')[:28]:28s} | {r.get('title', '')[:80]}")
        return 0

    queries = args.queries or DEFAULT_QUERIES
    added = 0
    for q in queries:
        try:
            entries = search(q, args.limit)
        except Exception as e:
            print(f"[!] «{q}»: {e}")
            if "таймаут" in str(e) or "Connection" in str(e) or "yt-dlp:" in str(e):
                print("    Похоже, YouTube недоступен — включите VPN и повторите.")
                break
            continue
        n_new = 0
        for it in entries:
            if not isinstance(it, dict):
                continue
            vid = it.get("id") or ""
            if not vid or vid in seen:
                continue
            dur = it.get("duration")
            try:
                dur = int(round(float(dur))) if dur is not None else 0
            except Exception:
                dur = 0
            if not (args.min_dur <= dur <= args.max_dur):
                continue
            seen.add(vid)
            title = (it.get("title") or "").replace("\n", " ").strip()
            rows.append({
                "query": q, "youtube_id": vid,
                "url": it.get("url") or f"https://www.youtube.com/watch?v={vid}",
                "duration_sec": dur, "title": title,
                "channel": it.get("channel") or it.get("uploader") or "",
                "views": it.get("view_count") if it.get("view_count") is not None else "",
            })
            n_new += 1
            added += 1
            print(f"  + [{vid}] {dur:>5}с  {title[:85]}")
        print(f"«{q}»: +{n_new} новых (найдено {len(entries)})")
        time.sleep(args.sleep)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"\nДобавлено кандидатов: {added}; всего в {out}: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
