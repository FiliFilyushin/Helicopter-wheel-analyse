"""Оценка модели: метрики детекции + ошибка центра колеса.

Считает:
  - стандартные метрики Ultralytics (mAP50, mAP50-95, precision, recall) на сплите;
  - сопоставление предсказаний с GT (по IoU): precision/recall/F1;
  - ошибку центра колеса в пикселях и в % от ширины кадра: медиана, среднее, p95, p99;
  - PCK@r: доля найденных колёс, у которых центр попал в радиус r*W кадра (r = 0.02, 0.05).

Примеры:
    python scripts/evaluate.py --model runs/train/yolo11n_640/weights/best.pt --split test
    python scripts/evaluate.py --model best.pt --split val --imgsz 960 --save-json outputs/eval/val.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(txt: Path, w: int, h: int):
    boxes = []
    if not txt.exists():
        return boxes
    for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        try:
            cx, cy, bw, bh = map(float, p[1:])
        except ValueError:
            continue
        boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def match(gt_boxes, pred_boxes, pred_conf, iou_thr: float):
    """Жадное сопоставление: каждая GT -> лучший свободный pred с IoU >= iou_thr."""
    order = sorted(range(len(pred_boxes)), key=lambda i: -pred_conf[i])
    used = set()
    pairs = []  # (gt_idx, pred_idx)
    for gi, g in enumerate(gt_boxes):
        best_j, best_iou = -1, iou_thr
        for j in order:
            if j in used:
                continue
            v = iou_xyxy(g, pred_boxes[j])
            if v >= best_iou:
                best_j, best_iou = j, v
        if best_j >= 0:
            used.add(best_j)
            pairs.append((gi, best_j))
    fp = len(pred_boxes) - len(pairs)
    return pairs, fp


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "dataset"), help="папка датасета (с images/, labels/, dataset.yaml)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-match", type=float, default=0.25, help="порог IoU для сопоставления pred и GT")
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-map", action="store_true", help="не запускать стандартный val Ultralytics (быстрее)")
    ap.add_argument("--save-json", default=None)
    args = ap.parse_args()

    import numpy as np
    from ultralytics import YOLO

    ds = Path(args.dataset)
    img_dir = ds / "images" / args.split
    lbl_dir = ds / "labels" / args.split
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS) if img_dir.is_dir() else []
    if not images:
        print(f"Нет изображений в {img_dir}. Сначала: python scripts/prepare_dataset.py")
        return 1

    model = YOLO(args.model)

    res_map = None
    if not args.no_map:
        try:
            m = model.val(data=str(ds / "dataset.yaml"), split=args.split, imgsz=args.imgsz,
                          conf=0.001, device=args.device, verbose=False, plots=False)
            res_map = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                       "precision": float(m.box.mp), "recall": float(m.box.mr)}
            print(f"Ultralytics val ({args.split}): mAP50={res_map['mAP50']:.4f}, "
                  f"mAP50-95={res_map['mAP50-95']:.4f}, P={res_map['precision']:.4f}, R={res_map['recall']:.4f}")
        except Exception as e:
            print(f"[!] Стандартный val не выполнился: {type(e).__name__}: {e}")

    err_px, err_norm = [], []
    n_gt = n_tp = n_fp = 0
    per_image = []
    for r in model.predict(source=[str(p) for p in images], imgsz=args.imgsz, conf=args.conf,
                           device=args.device, stream=True, verbose=False):
        img_path = Path(r.path)
        h, w = r.orig_shape
        gt = load_gt(lbl_dir / f"{img_path.stem}.txt", w, h)
        if r.boxes is not None and len(r.boxes):
            pb = r.boxes.xyxy.cpu().numpy().tolist()
            pc = r.boxes.conf.cpu().numpy().tolist()
        else:
            pb, pc = [], []
        pairs, fp = match(gt, pb, pc, args.iou_match)
        n_gt += len(gt)
        n_tp += len(pairs)
        n_fp += fp
        for gi, pj in pairs:
            g, p = gt[gi], pb[pj]
            gx, gy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
            px, py = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
            d = float(((gx - px) ** 2 + (gy - py) ** 2) ** 0.5)
            err_px.append(d)
            err_norm.append(d / w)
        per_image.append({"image": img_path.name, "gt": len(gt), "tp": len(pairs), "fp": fp})

    n_fn = n_gt - n_tp
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) else 0.0
    recall = n_tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    out = {
        "model": str(args.model), "split": args.split, "imgsz": args.imgsz, "conf": args.conf,
        "iou_match": args.iou_match, "images": len(images), "gt_wheels": n_gt,
        "tp": n_tp, "fp": n_fp, "fn": n_fn,
        "precision": precision, "recall": recall, "f1": f1, "map": res_map,
    }
    print(f"\nСопоставление (IoU>={args.iou_match}, conf>={args.conf}): изображений {len(images)}, GT колёс {n_gt}")
    print(f"  TP {n_tp} | FP {n_fp} | FN {n_fn}")
    print(f"  Precision {precision:.4f} | Recall {recall:.4f} | F1 {f1:.4f}")

    if err_px:
        e = np.asarray(err_px)
        en = np.asarray(err_norm)
        stats = {
            "px_median": float(np.median(e)), "px_mean": float(e.mean()),
            "px_p95": float(np.percentile(e, 95)), "px_p99": float(np.percentile(e, 99)),
            "norm_median": float(np.median(en)), "norm_p95": float(np.percentile(en, 95)),
            "pck@2%": float((en <= 0.02).mean()), "pck@5%": float((en <= 0.05).mean()),
        }
        out["center"] = stats
        print(f"  Ошибка центра: медиана {stats['px_median']:.2f} px ({stats['norm_median'] * 100:.2f}% ширины кадра) | "
              f"среднее {stats['px_mean']:.2f} px | p95 {stats['px_p95']:.2f} px | p99 {stats['px_p99']:.2f} px")
        print(f"  PCK@2% = {stats['pck@2%'] * 100:.1f}% | PCK@5% = {stats['pck@5%'] * 100:.1f}%")
    else:
        print("  Нет сопоставленных колёс — ошибку центра посчитать не удалось.")

    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        out["per_image"] = per_image
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  JSON: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
