"""Пересчёт сплита train/val/test ПО ВИДЕО (по суммарной длительности ~70/15/15).

Сплит назначается детерминированно: ролики сортируются по длительности (убыв.) и каждый
отправляется в тот сплит, где относительная «недозаполненность» (накопленная доля / целевая)
минимальна. Такой же алгоритм использовался при первичной регистрации.

Примеры:
    python scripts/split_videos.py            # пересчитать и записать data/videos.csv
    python scripts/split_videos.py --dry-run  # только показать
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["video_id", "file", "url", "helicopter", "view", "conditions", "lighting",
          "fps", "width", "height", "duration_sec", "split", "notes"]
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(ROOT / "data" / "videos.csv"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    p = Path(args.csv)
    with p.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("video_id")]
    if not rows:
        print("videos.csv пуст.")
        return 1

    rows.sort(key=lambda r: -float(r.get("duration_sec") or 0))
    totals = {s: 0.0 for s in TARGET}
    for r in rows:
        d = float(r.get("duration_sec") or 0)
        target = min(TARGET, key=lambda s: (totals[s] / TARGET[s]) if TARGET[s] > 0 else 0)
        r["split"] = target
        totals[target] += d

    total = sum(totals.values())
    print(f"Всего: {total:.0f} с")
    for s in TARGET:
        print(f"  {s:<5} {totals[s]:7.0f} с  ({totals[s] / total * 100:4.1f}%)")

    rows.sort(key=lambda r: r["video_id"])
    for r in rows:
        print(f"  {r['video_id'][:12]}  {r['split']:<5}  {float(r['duration_sec']):6.0f} с  {r['notes'][:55]}")

    if not args.dry_run:
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})
        print(f"\nЗаписано: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
