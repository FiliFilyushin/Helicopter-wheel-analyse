"""Предварительный отбор видео: где вертолёт вообще виден крупно (есть шанс разглядеть колёса).

Использует предобученную COCO-модель (yolo11n.pt): классы airplane/boat/truck как прокси
для «техники в кадре». Сохраняет data/screening.csv со статистикой по каждому видео:
    frames, frames_with_airplane, max_airplane_frac (макс. высота bbox / высота кадра), mean_conf

Это только ориентир для отбора роликов на разметку — не метрика качества.

Пример:
    python scripts/screen_videos.py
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
    ap.add_argument("--model", default=str(ROOT / "yolo11n.pt"))
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--out", default=str(ROOT / "data" / "screening.csv"))
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as e:
        print(f"ultralytics не установлен: {e}")
        return 1

    model = YOLO(args.model)
    names = model.names  # id -> name
    interesting = {i for i, n in names.items() if n in ("airplane", "boat", "truck", "car", "bus")}

    frames_root = Path(args.frames_dir)
    rows = []
    for vdir in sorted(p for p in frames_root.iterdir() if p.is_dir()):
        imgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not imgs:
            continue
        n_air = 0
        max_frac = 0.0
        confs = []
        # по одному кадру (на 4 ГБ VRAM большие батчи дают OOM)
        import cv2
        for p in imgs:
            img = cv2.imread(str(p))
            if img is None:
                continue
            r = model.predict(img, conf=args.conf, verbose=False, imgsz=640, device=0)[0]
            h, w = r.orig_shape
            if r.boxes is None or len(r.boxes) == 0:
                continue
            cls = r.boxes.cls.cpu().numpy().astype(int)
            xyxy = r.boxes.xyxy.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy()
            hit = False
            for k in range(len(cls)):
                if cls[k] in interesting:
                    frac = float(xyxy[k][3] - xyxy[k][1]) / h
                    if frac > max_frac:
                        max_frac = frac
                    confs.append(float(cf[k]))
                    hit = True
            if hit:
                n_air += 1
        rows.append({
            "video_id": vdir.name, "frames": len(imgs), "frames_with_tech": n_air,
            "max_obj_height_frac": round(max_frac, 3),
            "mean_conf": round(sum(confs) / len(confs), 3) if confs else 0.0,
        })
        print(f"{vdir.name[:12]}  кадров {len(imgs):4d}  с техникой {n_air:4d}  "
              f"макс.размер {max_frac:5.2f}  conf {rows[-1]['mean_conf']:.2f}")

    rows.sort(key=lambda r: -r["max_obj_height_frac"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "frames", "frames_with_tech", "max_obj_height_frac", "mean_conf"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nСохранено: {out}")
    print("Топ по крупности объекта:")
    for r in rows[:8]:
        print(f"  {r['video_id'][:12]}  {r['max_obj_height_frac']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
