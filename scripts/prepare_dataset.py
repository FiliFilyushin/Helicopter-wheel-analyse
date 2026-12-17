"""Сборка датасета YOLO из размеченных кадров с разделением ПО ВИДЕО.

Читает data/videos.csv (video_id, split), берёт кадры из data/frames/<video_id>/,
метки из data/labels/<video_id>/<stem>.txt и раскладывает:

    data/dataset/images/{train,val,test}/<stem>.jpg
    data/dataset/labels/{train,val,test}/<stem>.txt
    data/dataset/dataset.yaml
    data/dataset/split_info.json

Кадры без файла меток пропускаются (считаются неразмеченными).
Пустой .txt = кадр без колёс (валидный отрицательный пример).

Пример:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --videos-csv data/videos.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos-csv", default=str(ROOT / "data" / "videos.csv"))
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--labels-dir", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--out", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()

    csv_path = Path(args.videos_csv)
    if not csv_path.exists():
        print(f"Нет {csv_path}. Добавьте видео через scripts/add_video.py")
        return 1
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("video_id")]

    frames_dir, labels_dir, out = Path(args.frames_dir), Path(args.labels_dir), Path(args.out)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    # очищаем только сгенерированные images/labels
    for sub in ("images", "labels"):
        d = out / sub
        if d.exists():
            shutil.rmtree(d)
    for s in splits:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(lambda: {"images": 0, "boxes": 0, "empty_label_frames": 0, "skipped_unlabeled": 0, "videos": []})
    video_splits = {}
    errors = []

    for r in rows:
        vid = r["video_id"].strip()
        split = r.get("split", "train").strip() or "train"
        if split not in splits:
            errors.append(f"{vid}: неизвестный split '{split}'")
            continue
        if vid in video_splits:
            errors.append(f"{vid}: дубликат video_id в videos.csv")
            continue
        video_splits[vid] = split

        vdir = frames_dir / vid
        if not vdir.is_dir():
            errors.append(f"{vid}: нет кадров в {vdir} (запустите extract_frames.py)")
            continue

        imgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() in IMG_EXTS)
        n_added = 0
        for img in imgs:
            stem = img.stem
            lbl = labels_dir / vid / f"{stem}.txt"
            if not lbl.exists():
                stats[split]["skipped_unlabeled"] += 1
                continue
            dst_img = out / "images" / split / img.name
            dst_lbl = out / "labels" / split / f"{stem}.txt"
            if dst_img.exists() or dst_lbl.exists():
                errors.append(f"{vid}: коллизия имени файла {img.name}")
                continue
            shutil.copy2(img, dst_img)
            shutil.copy2(lbl, dst_lbl)
            n_added += 1
            stats[split]["images"] += 1
            n_boxes = 0
            for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    n_boxes += 1
            stats[split]["boxes"] += n_boxes
            if n_boxes == 0:
                stats[split]["empty_label_frames"] += 1
        if n_added:
            stats[split]["videos"].append(vid)

    # dataset.yaml (абсолютный путь — надёжнее для Ultralytics на Windows)
    yaml_text = (
        f"path: {out.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 1\n"
        f"names:\n  0: wheel\n"
    )
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    info = {
        "splits": {s: {"images": stats[s]["images"], "boxes": stats[s]["boxes"],
                       "empty_label_frames": stats[s]["empty_label_frames"],
                       "skipped_unlabeled": stats[s]["skipped_unlabeled"],
                       "videos": stats[s]["videos"]} for s in splits},
        "video_splits": video_splits,
    }
    (out / "split_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Датасет: {out.resolve()}")
    print(f"{'split':<6} {'видео':>6} {'кадров':>7} {'bbox':>7} {'пустых':>7} {'без меток':>10}")
    for s in splits:
        st = stats[s]
        print(f"{s:<6} {len(st['videos']):>6} {st['images']:>7} {st['boxes']:>7} "
              f"{st['empty_label_frames']:>7} {st['skipped_unlabeled']:>10}")
    if errors:
        print("\nЗамечания:")
        for e in errors:
            print("  -", e)
    if stats["train"]["images"] == 0 or stats["val"]["images"] == 0:
        print("\n[!] Для обучения нужны размеченные кадры минимум в train и val.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
