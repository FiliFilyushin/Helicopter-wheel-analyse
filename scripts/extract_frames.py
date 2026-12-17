"""Нарезка кадров из видео для разметки.

Примеры:
    # все видео из data/raw_videos с частотой 2 кадра/сек
    python scripts/extract_frames.py --all-raw --fps 2

    # один ролик, максимум 200 кадров
    python scripts/extract_frames.py --video data/raw_videos/mi8_01.mp4 --fps 2 --max-frames 200

Результат:
    data/frames/<video_id>/<video_id>_f<номер_кадра_в_исходнике>.jpg
    data/frames/<video_id>/frames.csv   (frame_idx, time_sec, file)
    data/frames/<video_id>/meta.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".ts"}


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_id(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")


def extract(video: Path, out_root: Path, fps: float, max_frames: int | None,
            quality: int, overwrite: bool) -> int:
    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imwrite_unicode

    vid = safe_id(video.stem)
    out = out_root / vid
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[!] Не открывается: {video}")
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(src_fps / fps))) if fps > 0 else 1
    actual_fps = src_fps / step

    rows = []
    idx = -1
    while True:
        ok = cap.grab()
        if not ok:
            break
        idx += 1
        if idx % step != 0:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        name = f"{vid}_f{idx:06d}.jpg"
        dst = out / name
        if overwrite or not dst.exists():
            ok_w = imwrite_unicode(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok_w and not dst.exists():
                print(f"[!] не удалось записать кадр: {dst}")
        if dst.exists():
            rows.append((idx, idx / src_fps, name))
        if max_frames and len(rows) >= max_frames:
            break
    cap.release()

    with (out / "frames.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "time_sec", "file"])
        w.writerows(rows)

    meta = {
        "video_id": vid, "source": str(video), "src_fps": src_fps,
        "total_frames": total, "step": step, "target_fps": fps,
        "actual_fps": actual_fps, "saved": len(rows),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{vid}: {len(rows)} кадров (шаг {step}, ~{actual_fps:.2f} кадр/с) -> {out}")
    return len(rows)


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", action="append", default=[], help="путь к видео (можно несколько раз)")
    ap.add_argument("--all-raw", action="store_true", help="все видео из --raw-dir")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw_videos"))
    ap.add_argument("--out", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--fps", type=float, default=2.0, help="частота сохранения кадров (0 = каждый кадр)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--overwrite", action="store_true", help="перезаписывать существующие кадры")
    args = ap.parse_args()

    videos: list[Path] = []
    for v in args.video:
        p = Path(v)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        videos.append(p)
    if args.all_raw:
        raw = Path(args.raw_dir)
        videos += sorted(p for p in raw.iterdir() if p.suffix.lower() in VIDEO_EXTS and p.is_file())

    if not videos:
        print("Нет видео для обработки. Положите ролики в data/raw_videos или укажите --video.")
        return 1

    out_root = Path(args.out)
    total = 0
    for v in videos:
        if not v.exists():
            print(f"[!] Не найден файл: {v}")
            continue
        total += extract(v, out_root, args.fps, args.max_frames, args.quality, args.overwrite)
    print(f"Итого кадров: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
