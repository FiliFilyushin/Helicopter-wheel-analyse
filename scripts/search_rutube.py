"""Поиск роликов о посадке вертолётов на палубу через API Rutube (YouTube на этом ПК недоступен).

Собирает кандидатов в data/candidates.csv (id, url, duration, title, query), чтобы затем
скачать отобранные ролики через yt-dlp.

Примеры:
    python scripts/search_rutube.py --queries "вертолет посадка на палубу" "helicopter deck landing"
    python scripts/search_rutube.py --limit 20 --min-dur 30 --max-dur 1800
    python scripts/search_rutube.py --queries "..." --tag mi8
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "data" / "candidates.csv"
FIELDS = ["query", "rutube_id", "url", "duration_sec", "title", "author"]

DEFAULT_QUERIES = [
    "вертолет посадка на палубу",
    "вертолёт садится на корабль",
    "посадка Ми-8 на палубу",
    "Ка-27 посадка на палубу",
    "Ка-32 посадка на палубу",
    "посадка вертолета на авианосец",
    "helicopter landing ship deck",
    "helicopter deck landing",
    "Mi-8 ship deck landing",
    "Ka-27 deck landing",
    "SH-60 deck landing",
    "MH-60 landing destroyer",
    "CH-53 landing ship deck",
    "Lynx helicopter deck landing",
    "AW159 deck landing",
    "NH90 deck landing frigate",
    "helicopter lands on destroyer",
    "вертолет взлет с палубы",
]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def search(query: str, limit: int = 20, timeout: int = 20):
    url = "https://rutube.ru/api/search/video/?" + urllib.parse.urlencode({"query": query, "limit": limit})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data.get("results", [])


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=15, help="результатов на запрос")
    ap.add_argument("--min-dur", type=int, default=20)
    ap.add_argument("--max-dur", type=int, default=3600)
    ap.add_argument("--out", default=str(OUT_CSV))
    ap.add_argument("--sleep", type=float, default=0.4)
    args = ap.parse_args()

    queries = args.queries or DEFAULT_QUERIES
    out = Path(args.out)
    seen = set()
    rows = []
    if out.exists():
        with out.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            seen = {r["rutube_id"] for r in rows}

    added = 0
    for q in queries:
        try:
            results = search(q, args.limit)
        except Exception as e:
            print(f"[!] «{q}»: ошибка запроса: {type(e).__name__}: {e}")
            continue
        n_new = 0
        for it in results:
            rid = it.get("id") or (it.get("video_url", "").rstrip("/").split("/")[-1])
            if not rid or rid in seen:
                continue
            dur = int(it.get("duration") or 0)
            if not (args.min_dur <= dur <= args.max_dur):
                continue
            seen.add(rid)
            rows.append({
                "query": q, "rutube_id": rid,
                "url": it.get("video_url") or f"https://rutube.ru/video/{rid}/",
                "duration_sec": dur, "title": (it.get("title") or "").replace("\n", " ").strip(),
                "author": ((it.get("author") or {}).get("name") or ""),
            })
            n_new += 1
            added += 1
            print(f"  + [{rid[:8]}] {dur:>5}с  {it.get('title', '')[:90]}")
        print(f"«{q}»: +{n_new} новых (всего найдено {len(results)})")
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
