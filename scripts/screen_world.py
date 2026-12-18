"""Оценка «насколько крупно вертолёт в кадре» через YOLO-World (текстовый промпт helicopter).

Нужна, чтобы отобрать кадры для пилотной разметки: где вертолёт занимает заметную часть
кадра и колёса вообще могут быть различимы. Результат: data/world_helicopter.csv
(video_id, frame, frac_height, frac_width, conf).

Запуск:
    python scripts/screen_world.py
    python scripts/screen_world.py --limit-per-video 20
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--model", default=str(ROOT / "yolov8s-worldv2.pt"))
    ap.add_argument("--prompt", default="helicopter")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "data" / "world_helicopter.csv"))
    ap.add_argument("--limit-per-video", type=int, default=25, help="сколько лучших кадров на ролик записать в отчёт")
    ap.add_argument("--videos", nargs="*", default=None,
                    help="обрабатывать только эти video_id (по умолчанию — все папки в data/frames)")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.set_classes([args.prompt])
    frames_root = Path(args.frames_dir)

    rows = []
    vdirs = sorted(p for p in frames_root.iterdir() if p.is_dir())
    if args.videos:
        wanted = {v[:12] if len(v) > 12 else v for v in args.videos}
        vdirs = [d for d in vdirs if d.name in args.videos or d.name[:12] in wanted]
    for vdir in vdirs:
        imgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not imgs:
            continue
        vrows = []
        for p in imgs:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            r = model.predict(img, conf=args.conf, imgsz=args.imgsz, verbose=False, device=0, iou=0.5)[0]
            best = (0.0, 0.0, 0.0)
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                cf = r.boxes.conf.cpu().numpy()
                for k in range(len(cf)):
                    fh = float(xyxy[k][3] - xyxy[k][1]) / h
                    fw = float(xyxy[k][2] - xyxy[k][0]) / w
                    if fh > best[0]:
                        best = (fh, fw, float(cf[k]))
            if best[0] > 0:
                vrows.append({"video_id": vdir.name, "frame": p.stem, "frac_height": round(best[0], 4),
                              "frac_width": round(best[1], 4), "conf": round(best[2], 3)})
        vrows.sort(key=lambda r: -r["frac_height"])
        rows.extend(vrows[: args.limit_per_video])
        big = sum(1 for r in vrows if r["frac_height"] >= 0.2)
        print(f"{vdir.name[:12]}  кадров с вертолётом {len(vrows):4d}  крупных (>=0.2H) {big:4d}  "
              f"макс.высота {vrows[0]['frac_height'] if vrows else 0:.2f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged = []
    processed = {d.name for d in vdirs}
    if args.videos and out.exists():
        with out.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("video_id") not in processed:
                    merged.append(r)
    merged.extend(rows)
    merged.sort(key=lambda r: (r.get("video_id", ""), -float(r.get("frac_height") or 0.0)))
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "frame", "frac_height", "frac_width", "conf"])
        w.writeheader()
        w.writerows(merged)
    print(f"\nСохранено: {out} ({len(rows)} новых кадров, всего в файле {len(merged)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
