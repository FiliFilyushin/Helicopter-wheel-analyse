"""Статистика и проверка качества разметки.

Примеры:
    python scripts/dataset_stats.py                 # сводка по data/labels
    python scripts/dataset_stats.py --show-samples 20 --out outputs/label_check
    python scripts/dataset_stats.py --check-frames  # сверить имена меток с кадрами в data/frames
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def read_boxes(txt: Path):
    boxes = []
    for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) == 5:
            try:
                boxes.append(tuple(float(x) for x in p[1:]))
            except ValueError:
                pass
    return boxes


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-dir", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--show-samples", type=int, default=0, help="сохранить N случайных кадров с нарисованными bbox")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "label_check"))
    ap.add_argument("--check-frames", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels_dir = Path(args.labels_dir)
    frames_dir = Path(args.frames_dir)
    if not labels_dir.exists():
        print("Нет data/labels — разметки пока нет.")
        return 0

    videos = sorted(p for p in labels_dir.iterdir() if p.is_dir())
    per_video = {}
    sizes = []
    small, huge, outside, empty_frames, total_boxes = 0, 0, 0, 0, 0
    issues = []
    samples = []

    for vd in videos:
        n_frames, n_boxes = 0, 0
        for txt in sorted(vd.glob("*.txt")):
            n_frames += 1
            boxes = read_boxes(txt)
            n_boxes += len(boxes)
            total_boxes += len(boxes)
            if not boxes:
                empty_frames += 1
            for (cx, cy, w, h) in boxes:
                sizes.append(max(w, h))
                if max(w, h) < 0.01:
                    small += 1
                if max(w, h) > 0.6:
                    huge += 1
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    outside += 1
        per_video[vd.name] = (n_frames, n_boxes)

    # проверка соответствия кадрам
    if args.check_frames and frames_dir.exists():
        for vd in videos:
            fdir = frames_dir / vd.name
            frame_stems = {p.stem for p in fdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}} if fdir.is_dir() else set()
            lbl_stems = {p.stem for p in vd.glob("*.txt")}
            orphan = lbl_stems - frame_stems
            if orphan:
                issues.append(f"{vd.name}: {len(orphan)} меток без кадров (напр. {sorted(orphan)[:3]})")
        unlabeled = 0
        for vd in sorted(p for p in frames_dir.iterdir() if p.is_dir()):
            fstems = {p.stem for p in vd.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
            lstems = {p.stem for p in (labels_dir / vd.name).glob("*.txt")} if (labels_dir / vd.name).is_dir() else set()
            unlabeled += len(fstems - lstems)
        print(f"Кадров без меток (ещё не размечено/пропущено): {unlabeled}")

    print(f"{'video_id':<28} {'кадров':>7} {'bbox':>6}")
    for name, (nf, nb) in per_video.items():
        print(f"{name:<28} {nf:>7} {nb:>6}")
    print(f"\nВсего видео: {len(videos)} | размеченных кадров: {sum(v[0] for v in per_video.values())} | "
          f"bbox: {total_boxes} | кадров без bbox: {empty_frames}")
    if sizes:
        sizes.sort()
        p = lambda q: sizes[min(len(sizes) - 1, int(q * len(sizes)))]
        print(f"Размер колеса (max(w,h) в долях кадра): min {sizes[0]:.4f} | p10 {p(0.1):.4f} | "
              f"медиана {p(0.5):.4f} | p90 {p(0.9):.4f} | max {sizes[-1]:.4f}")
    print(f"Подозрительные bbox: очень мелкие (<1% кадра): {small}, очень крупные (>60%): {huge}, вне [0,1]: {outside}")
    if issues:
        print("Проблемы:")
        for i in issues:
            print("  -", i)
    else:
        print("Проблем с соответствием меток и кадров не найдено.")

    if args.show_samples > 0:
        import cv2
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from imgio import imread_unicode, imwrite_unicode

        all_txt = [t for vd in videos for t in sorted(vd.glob("*.txt"))]
        rng = random.Random(args.seed)
        rng.shuffle(all_txt)
        shown = 0
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for txt in all_txt:
            vid = txt.parent.name
            img_path = None
            for ext in (".jpg", ".jpeg", ".png"):
                cand = frames_dir / vid / f"{txt.stem}{ext}"
                if cand.exists():
                    img_path = cand
                    break
            if img_path is None:
                continue
            img = imread_unicode(img_path)
            if img is None:
                continue
            H, W = img.shape[:2]
            for (cx, cy, w, h) in read_boxes(txt):
                x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H)
                x2, y2 = int((cx + w / 2) * W), int((cy + h / 2) * H)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.circle(img, (int(cx * W), int(cy * H)), 3, (0, 0, 255), -1)
            imwrite_unicode(str(out / f"{txt.stem}.jpg"), img)
            shown += 1
            if shown >= args.show_samples:
                break
        print(f"Сохранено примеров с bbox: {shown} -> {out}")

        # статистика числа колёс на кадр
        cnt = Counter(len(read_boxes(t)) for t in all_txt)
        print("Колёс на кадр:", dict(sorted(cnt.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
