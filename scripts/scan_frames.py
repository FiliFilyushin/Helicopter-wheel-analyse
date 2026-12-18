"""Скан неразмеченных кадров моделью: где модель видит колёса (кандидаты на доразметку).

Проходит по data/frames/<video_id>/*.jpg (кадры нарезаны ~1 кадр/с), для каждого кадра без
финальной метки запускает YOLO-модель с низким порогом conf и пишет сводку в CSV:
    video_id, split, frame, time_sec, n_det, n_015, n_030, max_conf, max_side_frac
где n_det — число боксов с conf >= --conf, n_015 / n_030 — с conf >= 0.15 / 0.30,
max_conf — максимальная уверенность, max_side_frac — сторона самого уверенного бокса
(доля высоты кадра). По этому CSV скрипт select_extra_frames.py отбирает кадры для разметки.

Примеры:
    python scripts/scan_frames.py --augment            # TTA, точнее (~3-4 мин на 19 роликах)
    python scripts/scan_frames.py --no-augment         # быстрее (~2 мин)
    python scripts/scan_frames.py --only-unlabeled     # по умолчанию: кадры с меткой пропускаются
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
FIELDS = ["video_id", "split", "frame", "time_sec", "n_det", "n_015", "n_030", "max_conf", "max_side_frac"]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "runs" / "train" / "yolo11n_640" / "weights" / "best.pt"))
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--labels-dir", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--videos-csv", default=str(ROOT / "data" / "videos.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "frame_scan.csv"))
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                    help="TTA при инференсе (по умолчанию включено: лучше ловит мелкие колёса)")
    ap.add_argument("--device", default="", help="'' = авто (GPU если есть), '0', 'cpu'")
    ap.add_argument("--only-unlabeled", action=argparse.BooleanOptionalAction, default=True,
                    help="пропускать кадры, у которых уже есть финальная метка в data/labels")
    ap.add_argument("--limit-frames", type=int, default=0, help="для отладки: обработать не больше N кадров")
    ap.add_argument("--videos", nargs="*", default=None,
                    help="сканировать только эти video_id (по умолчанию — все папки в data/frames)")
    return ap.parse_args()


def main() -> int:
    _utf8_stdout()
    args = parse_args()

    import torch
    from ultralytics import YOLO

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imread_unicode

    frames_root = Path(args.frames_dir)
    labels_root = Path(args.labels_dir)
    splits: dict[str, str] = {}
    if Path(args.videos_csv).exists():
        with open(args.videos_csv, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                splits[r["video_id"]] = r.get("split", "")

    # список кадров + time_sec из frames.csv (если есть)
    items: list[tuple[str, str, float, Path]] = []
    vids = sorted(p.name for p in frames_root.iterdir() if p.is_dir())
    if args.videos:
        wanted = {v[:12] if len(v) > 12 else v for v in args.videos}
        vids = [v for v in vids if v in args.videos or v[:12] in wanted]
    for vid in vids:
        vdir = frames_root / vid
        times: dict[str, float] = {}
        fcsv = vdir / "frames.csv"
        if fcsv.exists():
            with fcsv.open(encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    stem = Path(r["file"]).stem
                    times[stem] = float(r.get("time_sec") or 0.0)
        for p in sorted(vdir.iterdir()):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            if args.only_unlabeled and (labels_root / vid / f"{p.stem}.txt").exists():
                continue
            items.append((vid, p.stem, times.get(p.stem, 0.0), p))

    if args.limit_frames:
        items = items[:args.limit_frames]
    if not items:
        print("Нет кадров для сканирования.")
        return 0

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(args.model))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скан: {len(items)} неразмеченных кадров | модель: {Path(args.model).name} | conf: {args.conf} | "
          f"imgsz: {args.imgsz} | TTA: {args.augment} | device: {device}", flush=True)

    t0 = time.perf_counter()
    n_with = 0
    n_det = 0
    new_rows: list[dict] = []
    for k, (vid, stem, tsec, p) in enumerate(items, 1):
        img = imread_unicode(p)
        if img is None:
            continue
        h, ww = img.shape[:2]
        res = model.predict(img, conf=args.conf, iou=args.iou, imgsz=args.imgsz, augment=args.augment,
                            device=device, verbose=False)[0]
        confs: list[float] = []
        sides: list[float] = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            cf = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c in zip(xyxy, cf):
                confs.append(float(c))
                sides.append(max(float(x2) - float(x1), float(y2) - float(y1)))
        max_conf = max(confs) if confs else 0.0
        if confs:
            best = max(range(len(confs)), key=lambda i: confs[i])
            max_side_frac = sides[best] / h if h else 0.0
            n_with += 1
            n_det += len(confs)
        else:
            max_side_frac = 0.0
        new_rows.append({
            "video_id": vid, "split": splits.get(vid, ""), "frame": stem, "time_sec": round(tsec, 2),
            "n_det": len(confs),
            "n_015": sum(1 for c in confs if c >= 0.15),
            "n_030": sum(1 for c in confs if c >= 0.30),
            "max_conf": round(max_conf, 4),
            "max_side_frac": round(max_side_frac, 4),
        })
        if k % 100 == 0 or k == len(items):
            el = time.perf_counter() - t0
            print(f"  [{k}/{len(items)}] {k / len(items) * 100:3.0f}% | прошло {el:.0f} с | "
                  f"кадров с детекциями: {n_with} | боксов: {n_det}", flush=True)

    # при сканировании подмножества роликов (--videos) сохраняем строки остальных роликов
    merged: list[dict] = []
    scanned_vids = {r["video_id"] for r in new_rows}
    if args.videos and out_path.exists():
        with out_path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("video_id") not in scanned_vids:
                    merged.append(r)
    merged.extend(new_rows)
    merged.sort(key=lambda r: (r.get("video_id", ""), r.get("frame", "")))
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(merged)
    print(f"Готово: {out_path} ({len(items)} кадров, с детекциями {n_with}, боксов {n_det}; "
          f"строк в файле {len(merged)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
