"""Контактные листы (превью) для быстрой оценки видео: N кадров с таймкодами в одной картинке.

Примеры:
    python scripts/preview_videos.py                       # все ролики из data/raw_videos
    python scripts/preview_videos.py --video путь.mp4 --frames 9
Результат: outputs/previews/<video_id>.jpg
"""
from __future__ import annotations

import argparse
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


def contact_sheet(video: Path, out: Path, n_frames: int, thumb_w: int, cols: int) -> bool:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imwrite_unicode

    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[!] не открывается: {video}")
        return False
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if total <= 0:
        print(f"[!] не удалось определить число кадров: {video}")
        return False

    idxs = [int(total * (k + 0.5) / n_frames) for k in range(n_frames)]
    thumbs = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        th = int(round(thumb_w * h / w))
        fr = cv2.resize(fr, (thumb_w, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(fr, (0, 0), (78, 20), (0, 0, 0), -1)
        cv2.putText(fr, f"{i / fps:.1f}s", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(fr)
    cap.release()
    if not thumbs:
        return False

    th = thumbs[0].shape[0]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * th, cols * thumb_w, 3), 30, np.uint8)
    for k, t in enumerate(thumbs):
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * thumb_w:(c + 1) * thumb_w] = t
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = imwrite_unicode(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return ok
    return True


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw_videos"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "previews"))
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--thumb-w", type=int, default=320)
    ap.add_argument("--cols", type=int, default=3)
    args = ap.parse_args()

    videos = []
    for v in args.video:
        p = Path(v)
        videos.append(p if p.is_absolute() else (ROOT / p).resolve())
    if not videos:
        raw = Path(args.raw_dir)
        videos = sorted(p for p in raw.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)

    ok = 0
    for v in videos:
        out = Path(args.out_dir) / f"{v.stem}.jpg"
        if contact_sheet(v, out, args.frames, args.thumb_w, args.cols):
            ok += 1
            print(f"  {v.stem[:12]} -> {out}")
    print(f"Готово: {ok}/{len(videos)} превью -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
