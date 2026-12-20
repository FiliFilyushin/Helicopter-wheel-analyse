"""Регистрация скачанных видео в data/videos.csv: параметры определяются автоматически.

Берёт файлы из data/raw_videos, сопоставляет с data/candidates.csv (название/ссылка),
считывает fps/размер/длительность и добавляет в data/videos.csv. Сплит назначается
автоматически: ролики сортируются по имени и распределяются train/val/test так, чтобы
доли были ~70/15/15 по суммарной длительности. Уже добавленные ролики не трогаются,
если не указан --force.

Примеры:
    python scripts/register_videos.py
    python scripts/register_videos.py --list
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def guess_attrs(title: str):
    t = title.lower()
    heli = ""
    for key, name in (("ка-27", "Ка-27"), ("ка 27", "Ка-27"), ("ка-32", "Ка-32"), ("ка-29", "Ка-29"),
                      ("ми-8", "Ми-8"), ("ми 8", "Ми-8"), ("ми-26", "Ми-26"), ("ми-24", "Ми-24"),
                      ("ми-2", "Ми-2"), ("ансат", "Ансат"), ("sh-60", "SH-60"), ("mh-60", "MH-60"),
                      ("uh-60", "UH-60"), ("seahawk", "SH-60"), ("aw139", "AW139"), ("nh90", "NH90")):
        if key in t:
            heli = name
            break
    if any(k in t for k in ("шторм", "волн", "качающ", "сложн", "метео", "жесть")):
        cond = "rough_sea"
    else:
        cond = "clear"
    view = "deck"
    if any(k in t for k in ("самолёт", "самолет", "су-33", "су 33", "миг", "як-38", "як 38")) and "вертол" not in t:
        view = "other"
    return heli, view, cond


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw_videos"))
    ap.add_argument("--csv", default=str(ROOT / "data" / "videos.csv"))
    ap.add_argument("--candidates", default=str(ROOT / "data" / "candidates.csv"))
    ap.add_argument("--force", action="store_true", help="перезаписать записи существующих видео")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    fields = ["video_id", "file", "url", "helicopter", "view", "conditions", "lighting",
              "fps", "width", "height", "duration_sec", "split", "notes"]
    rows = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("video_id")]

    if args.list:
        for r in rows:
            print(f"{r['video_id'][:12]:<12} {r['split']:<5} {r['width']}x{r['height']} "
                  f"{float(r['duration_sec'] or 0):5.0f}s {r['helicopter']:<6} {r['conditions']:<10} {r['notes'][:60]}")
        return 0

    import cv2

    known = {r["video_id"]: r for r in rows}
    cand = {}
    cp = Path(args.candidates)
    if cp.exists():
        with cp.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                cand[r["rutube_id"]] = r

    raw = Path(args.raw_dir)
    files = sorted(p for p in raw.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    added = 0
    for p in files:
        vid = p.stem
        if vid in known and not args.force:
            continue
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            print(f"[!] не открывается: {p.name}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        dur = n / fps if fps > 0 else 0.0
        c = cand.get(vid, {})
        title = c.get("title", "")
        heli, view, cond = guess_attrs(title)
        known[vid] = {
            "video_id": vid, "file": str(p.relative_to(ROOT)).replace("\\", "/"),
            "url": c.get("url", ""), "helicopter": heli, "view": view, "conditions": cond,
            "lighting": "day", "fps": f"{fps:.3f}", "width": w, "height": h,
            "duration_sec": f"{dur:.1f}", "split": "", "notes": title[:90],
        }
        added += 1

    # авто-сплит по суммарной длительности: ~70/15/15, чередованием после сортировки по длительности
    rows = list(known.values())
    unassigned = [r for r in rows if not r.get("split")]
    if unassigned:
        unassigned.sort(key=lambda r: -float(r.get("duration_sec") or 0))
        totals = {"train": 0.0, "val": 0.0, "test": 0.0}
        # самые длинные — в test (оценка на «других» роликах), затем val, остальное train
        for r in unassigned:
            d = float(r.get("duration_sec") or 0)
            target = min(totals, key=lambda s: totals[s] / {"train": 0.7, "val": 0.15, "test": 0.15}[s])
            r["split"] = target
            totals[target] += d
        print("Авто-сплит (по суммарной длительности):", {k: round(v) for k, v in totals.items()}, "с")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    print(f"Добавлено видео: {added}; всего в videos.csv: {len(rows)}")
    for r in rows:
        print(f"  {r['video_id'][:12]:<12} {r['split']:<5} {r['width']}x{r['height']:<4} "
              f"{float(r['duration_sec']):5.0f}s {r['helicopter']:<6} {r['conditions']:<10} {r['notes'][:52]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
