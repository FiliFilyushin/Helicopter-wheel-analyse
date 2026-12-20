"""Предразметка (черновики меток) неразмеченных кадров моделью YOLO.

Пишет черновики в data/draft_labels/<video_id>/<frame>.txt (формат YOLO, класс 0 = wheel)
ТОЛЬКО для кадров, где модель что-то нашла. Кадры без детекций остаются неразмеченными.
Финальные метки data/labels/ не трогаются: аннотатор подхватывает черновик, когда метки ещё нет,
показывает боксы, вы их правите и нажимаете D / S — кадр сохраняется в data/labels и черновик удаляется.

Примеры:
    python scripts/predraft_labels.py --pilot                    # все неразмеченные пилотные кадры
    python scripts/predraft_labels.py --list data/extra_frames.txt   # батч 2 (отбор select_extra_frames.py)
    python scripts/predraft_labels.py --pilot --conf 0.15 --augment
    python scripts/predraft_labels.py --pilot --dry-run          # только статистика, ничего не писать
    python scripts/predraft_labels.py --pilot --overwrite        # перезаписать существующие черновики
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_OUT = ROOT / "data" / "draft_labels"


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def collect_frames(args) -> list[tuple[str, str, Path]]:
    """Список (video_id, stem, путь_к_кадру) для предразметки."""
    frames_root = Path(args.frames_dir)
    labels_root = Path(args.labels_dir)
    draft_root = Path(args.out_dir)
    items: list[tuple[str, str, Path]] = []
    list_file = getattr(args, "list", None)
    if args.pilot or list_file:
        pf = Path(list_file) if list_file else Path(args.pilot_file)
        if not pf.exists():
            print(f"Нет списка кадров: {pf}")
            return []
        for line in pf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "/" not in line:
                continue
            vid, stem = line.split("/", 1)
            p = frames_root / vid / f"{stem}.jpg"
            if not p.exists():
                continue
            items.append((vid, stem, p))
    else:
        for vdir in sorted(p for p in frames_root.iterdir() if p.is_dir()):
            for p in sorted(vdir.iterdir()):
                if p.suffix.lower() in IMG_EXTS:
                    items.append((vdir.name, p.stem, p))
    out = []
    for vid, stem, p in items:
        if not args.overwrite:
            if (labels_root / vid / f"{stem}.txt").exists():   # уже размечен вручную
                continue
            if (draft_root / vid / f"{stem}.txt").exists():    # черновик уже есть
                continue
        out.append((vid, stem, p))
    return out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "runs" / "train" / "yolo11n_640" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.15, help="порог уверенности для черновика")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                    help="TTA при инференсе (выше recall; по умолчанию включено)")
    ap.add_argument("--device", default="", help="'' = авто (GPU если есть), '0', 'cpu'")
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--labels-dir", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--pilot", action="store_true", help="только кадры из data/pilot_frames.txt")
    ap.add_argument("--pilot-file", default=str(ROOT / "data" / "pilot_frames.txt"))
    ap.add_argument("--list", default=None,
                    help="файл со своим списком кадров (<video_id>/<frame_stem> по строке), "
                         "например data/extra_frames.txt (батч 2)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT), help="куда писать черновики")
    ap.add_argument("--overwrite", action="store_true",
                    help="перезаписать существующие черновики и кадры, у которых уже есть финальная метка")
    ap.add_argument("--dry-run", action="store_true", help="только статистика, файлы не писать")
    ap.add_argument("--thresholds", default="0.10,0.15,0.20,0.25,0.30",
                    help="пороги для статистики в --dry-run (через запятую)")
    return ap.parse_args()


def main() -> int:
    _utf8_stdout()
    args = parse_args()

    import cv2
    import torch
    from ultralytics import YOLO

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imread_unicode

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Модель не найдена: {model_path}")
        return 1

    frames = collect_frames(args)
    if not frames:
        print("Нечего предразмечать: все целевые кадры уже имеют метки/черновики.")
        return 0

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(args.model))
    out_root = Path(args.out_dir)
    dry = args.dry_run
    thresholds = sorted({round(float(x), 3) for x in args.thresholds.split(",")})

    all_confs: list[float] = []
    per_frame_boxes: list[tuple[str, str, list[float]]] = []
    n_written = 0
    n_empty = 0
    n_boxes = 0

    print(f"Кадров к предразметке: {len(frames)} | модель: {model_path.name} | conf: {args.conf} | "
          f"imgsz: {args.imgsz} | TTA: {args.augment} | device: {device}")
    for k, (vid, stem, path) in enumerate(frames, 1):
        img = imread_unicode(path)
        if img is None:
            print(f"  [!] не читается кадр: {path}")
            continue
        h, w = img.shape[:2]
        res = model.predict(img, conf=min(args.conf, min(thresholds)) if dry else args.conf,
                            iou=args.iou, imgsz=args.imgsz, augment=args.augment,
                            device=device, verbose=False)[0]
        confs: list[float] = []
        lines: list[str] = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            cf = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c in zip(xyxy, cf):
                x1 = max(0.0, min(float(x1), w))
                x2 = max(0.0, min(float(x2), w))
                y1 = max(0.0, min(float(y1), h))
                y2 = max(0.0, min(float(y2), h))
                bw, bh = x2 - x1, y2 - y1
                if bw < 2 or bh < 2:
                    continue
                confs.append(float(c))
                if (not dry) and float(c) >= args.conf:
                    lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        all_confs.extend(confs)
        per_frame_boxes.append((vid, stem, confs))
        if dry:
            if k % 10 == 0:
                print(f"  {k}/{len(frames)}...")
            continue
        if lines:
            p = out_root / vid / f"{stem}.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            n_written += 1
            n_boxes += len(lines)
            print(f"  [{k}/{len(frames)}] {vid[:12]}/{stem[-10:]}: {len(lines)} bbox")
        else:
            n_empty += 1

    if dry:
        print(f"\nСтатистика по {len(per_frame_boxes)} кадрам (conf >= порога):")
        for thr in thresholds:
            nf = sum(1 for _, _, cs in per_frame_boxes if any(c >= thr for c in cs))
            nb = sum(1 for _, _, cs in per_frame_boxes if any(c >= thr for c in cs) for c in cs if c >= thr)
            print(f"  conf >= {thr:.2f}: кадров с боксами {nf:3d}/{len(per_frame_boxes)} | боксов {nb:4d} | "
                  f"в среднем {nb / max(1, nf):.1f} на кадр")
        no_det = [f"{v[:10]}/{s[-8:]}" for v, s, cs in per_frame_boxes if not cs]
        if no_det:
            print(f"  кадров без детекций (conf >= {min(thresholds)}): {len(no_det)}: {', '.join(no_det[:12])}")
        return 0

    manifest = {
        "model": str(model_path), "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz,
        "augment": args.augment, "device": device, "frames_attempted": len(frames),
        "frames_with_draft": n_written, "frames_without_detections": n_empty, "boxes": n_boxes,
    }
    if out_root.exists() or n_written:
        out_root.mkdir(parents=True, exist_ok=True)
        # не затираем манифест от предыдущего запуска без --overwrite
        mp = out_root / "_manifest.json"
        if mp.exists() and not args.overwrite:
            prev = json.loads(mp.read_text(encoding="utf-8"))
            manifest["frames_attempted"] += int(prev.get("frames_attempted", 0))
            manifest["frames_with_draft"] += int(prev.get("frames_with_draft", 0))
            manifest["frames_without_detections"] += int(prev.get("frames_without_detections", 0))
            manifest["boxes"] += int(prev.get("boxes", 0))
        mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nЧерновики: {n_written} кадров с боксами ({n_boxes} bbox) | кадров без детекций: {n_empty} | "
          f"папка: {out_root}")
    if args.list:
        hint = f".\\.venv\\Scripts\\python.exe scripts\\annotate.py --all --list {args.list}"
    elif args.pilot:
        hint = ".\\.venv\\Scripts\\python.exe scripts\\annotate.py --all --pilot"
    else:
        hint = ".\\.venv\\Scripts\\python.exe scripts\\annotate.py --all"
    print(f"Дальше: {hint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
