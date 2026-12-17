"""Добавление видео в data/videos.csv (с автоматическим определением параметров).

Примеры:
    python scripts/add_video.py data/raw_videos/mi8_deck_01.mp4 --helicopter Mi-8 --view deck --split train
    python scripts/add_video.py --list
    python scripts/add_video.py data/raw_videos/cut.mp4 --duration 90   # обрезать первые 90 с

Сплит (train/val/test) задаётся по ВИДЕО, а не по кадрам: все кадры ролика попадают в один сплит.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "videos.csv"
FIELDS = ["video_id", "file", "url", "helicopter", "view", "conditions", "lighting",
          "fps", "width", "height", "duration_sec", "split", "notes"]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_id(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")


def probe(path: Path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"не удалось открыть видео: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = n / fps if fps > 0 else 0.0
    return fps, w, h, dur


def read_rows():
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(rows):
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="путь к видеофайлу (относительно корня проекта или абсолютный)")
    ap.add_argument("--video-id", default=None, help="id ролика (по умолчанию — имя файла без расширения)")
    ap.add_argument("--url", default="", help="ссылка на источник")
    ap.add_argument("--helicopter", default="", help="тип вертолёта: Ми-8, Ка-27, SH-60, ...")
    ap.add_argument("--view", default="", help="ракурс: deck / side / air / other")
    ap.add_argument("--conditions", default="", help="условия: clear / rain / spray / dust / night ...")
    ap.add_argument("--lighting", default="", help="освещение: day / dusk / night / overcast")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--notes", default="")
    ap.add_argument("--duration", type=float, default=None, help="обрезать ролик до N секунд (перекодирует через opencv)")
    ap.add_argument("--list", action="store_true", help="показать текущую таблицу")
    args = ap.parse_args()

    rows = read_rows()

    if args.list:
        if not rows:
            print("videos.csv пуст.")
            return 0
        print(f"{'video_id':<28} {'split':<6} {'fps':>5} {'size':>11} {'dur':>7}  helicopter / view / conditions")
        for r in rows:
            print(f"{r['video_id']:<28} {r['split']:<6} {r.get('fps', ''):>5} "
                  f"{(r.get('width', '') + 'x' + r.get('height', '')):>11} {r.get('duration_sec', ''):>7}  "
                  f"{r.get('helicopter', '')} / {r.get('view', '')} / {r.get('conditions', '')}")
        return 0

    if not args.video:
        ap.error("укажите путь к видео или --list")

    path = Path(args.video)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    if not path.exists():
        print(f"Файл не найден: {path}")
        return 1

    if args.duration:
        import cv2
        fps, w, h, dur = probe(path)
        if dur > args.duration:
            cap = cv2.VideoCapture(str(path))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            tmp = path.with_name(path.stem + "_cut.mp4")
            writer = cv2.VideoWriter(str(tmp), fourcc, fps, (w, h))
            limit = int(args.duration * fps)
            for i in range(limit):
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
            cap.release()
            writer.release()
            path = tmp
            print(f"Обрезано до {args.duration} с -> {path.name}")

    fps, w, h, dur = probe(path)
    vid = safe_id(args.video_id or path.stem)

    existing = {r["video_id"] for r in rows}
    if vid in existing:
        rows = [r for r in rows if r["video_id"] != vid]

    try:
        rel = path.relative_to(ROOT).as_posix()
    except ValueError:
        rel = str(path)

    rows.append({
        "video_id": vid, "file": rel, "url": args.url, "helicopter": args.helicopter,
        "view": args.view, "conditions": args.conditions, "lighting": args.lighting,
        "fps": f"{fps:.3f}", "width": w, "height": h, "duration_sec": f"{dur:.1f}",
        "split": args.split, "notes": args.notes,
    })
    write_rows(rows)
    print(f"Добавлено: {vid} | split={args.split} | {w}x{h} @ {fps:.2f} fps | {dur:.1f} с")
    print(f"Всего видео в videos.csv: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
