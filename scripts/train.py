"""Обучение YOLO-детектора колёс (класс wheel).

Примеры:
    python scripts/train.py                                  # yolo11n, 100 эпох, batch 8, imgsz 640
    python scripts/train.py --model yolo11s.pt --imgsz 960 --batch 4 --name yolo11s_960
    python scripts/train.py --resume                         # продолжить прерванное обучение

Результаты: runs/train/<name>/weights/best.pt, runs/train/<name>/results.csv, кривые и матрица ошибок.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n.pt", help="предобученные веса или свой .pt")
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset" / "dataset.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0", help="'0' = GPU, 'cpu' = CPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=25, help="ранняя остановка, если mAP не растёт N эпох")
    ap.add_argument("--project", default=str(ROOT / "runs" / "train"))
    ap.add_argument("--name", default="yolo11n_640")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", action="store_true", help="кэшировать изображения в RAM (быстрее, если хватает памяти)")
    ap.add_argument("--no-amp", action="store_true", help="отключить смешанную точность (нужно на части старых GPU)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    data_path = Path(args.data)
    if not args.resume and not data_path.exists():
        print(f"Нет {data_path}. Сначала подготовьте датасет: python scripts/prepare_dataset.py")
        return 1

    if args.resume:
        last = Path(args.project) / args.name / "weights" / "last.pt"
        if not last.exists():
            print(f"Нет чекпоинта для продолжения: {last}")
            return 1
        model = YOLO(str(last))
        model.train(resume=True)
        return 0

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        seed=args.seed,
        deterministic=False,
        pretrained=True,
        cache=args.cache,
        amp=not args.no_amp,
        cos_lr=True,
        close_mosaic=10,
        # аугментации под колёса на палубе
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.5,   # цвет/яркость: разное освещение
        degrees=0.0,                           # горизонт не заваливаем
        translate=0.1, scale=0.5,              # разный масштаб/кадрирование
        fliplr=0.5, flipud=0.0,
        mosaic=1.0, mixup=0.0,
        erasing=0.2,                            # окклюзии (случайные маски)
        verbose=True,
        exist_ok=True,
    )
    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nГотово. Лучшие веса: {best}")
    print(f"Проверить: python scripts/evaluate.py --model \"{best}\" --split val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
