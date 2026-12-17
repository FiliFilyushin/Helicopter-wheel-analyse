"""Формирование пилотного списка кадров для разметки.

Из data/world_helicopter.csv берёт кадры, где вертолёт крупный, и равномерно по времени
отбирает до N кадров на ролик. Результат: data/pilot_frames.txt (по строке "<video_id>/<frame_stem>").

Запуск:
    python scripts/make_pilot_list.py                 # до 10 кадров на видео
    python scripts/make_pilot_list.py --per-video 8 --min-frac 0.25
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world-csv", default=str(ROOT / "data" / "world_helicopter.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "pilot_frames.txt"))
    ap.add_argument("--per-video", type=int, default=10)
    ap.add_argument("--min-frac", type=float, default=0.25, help="мин. доля высоты кадра, занятая вертолётом")
    ap.add_argument("--min-conf", type=float, default=0.25)
    args = ap.parse_args()

    by_video: dict[str, list[dict]] = defaultdict(list)
    with open(args.world_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if float(r["frac_height"]) >= args.min_frac and float(r["conf"]) >= args.min_conf:
                by_video[r["video_id"]].append(r)

    out_lines = []
    print(f"{'video_id':<14} {'отобрано':>8}  (из прошедших фильтр)")
    for vid, rows in by_video.items():
        rows.sort(key=lambda r: r["frame"])
        n = len(rows)
        k = min(args.per_video, n)
        if k == 0:
            continue
        # равномерно по времени
        idx = sorted({round(i * (n - 1) / max(1, k - 1)) for i in range(k)}) if k > 1 else [0]
        sel = [rows[i] for i in idx]
        for r in sel:
            out_lines.append(f"{vid}/{r['frame']}")
        print(f"{vid[:14]:<14} {len(sel):>8}  из {n}")

    out = Path(args.out)
    out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"\nПилотный список: {len(out_lines)} кадров -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
