"""Проверка окружения: Python, PyTorch/CUDA, Ultralytics и скорость YOLO на GPU.

Запуск:
    .venv\\Scripts\\python.exe scripts\\check_env.py
    .venv\\Scripts\\python.exe scripts\\check_env.py --no-bench   # без загрузки модели
"""
from __future__ import annotations

import argparse
import platform
import sys
import time


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args()

    ok = True
    print(f"Python : {sys.version.split()[0]} ({platform.platform()})")
    print(f"Exe    : {sys.executable}")

    try:
        import numpy as np
        print(f"numpy  : {np.__version__}")
    except Exception as e:  # pragma: no cover
        print(f"numpy  : НЕ УСТАНОВЛЕН ({e})")
        return 1

    try:
        import torch
    except Exception as e:
        print(f"torch  : НЕ УСТАНОВЛЕН ({e})")
        return 1

    print(f"torch  : {torch.__version__} (cuda build: {torch.version.cuda})")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA   : {'доступна' if cuda_ok else 'НЕДОСТУПНА'}")

    device = "cpu"
    if cuda_ok:
        device = "0"
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        print(f"GPU    : {name} | sm_{cap[0]}{cap[1]} | VRAM {props.total_memory / 1024 ** 3:.2f} GiB")
        try:
            a = torch.randn(512, 512, device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                a = a @ a
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 20
            print(f"Matmul : 512x512 на GPU: {dt * 1000:.2f} мс")
        except Exception as e:
            ok = False
            print(f"Matmul : ОШИБКА на GPU: {e}")
    else:
        print("ВНИМАНИЕ: обучение/инференс пойдут на CPU (медленно).")

    try:
        import ultralytics
        from ultralytics import YOLO
        print(f"ultralytics: {ultralytics.__version__}")
    except Exception as e:
        print(f"ultralytics: НЕ УСТАНОВЛЕН ({e})")
        return 1

    if args.no_bench:
        return 0 if ok else 2

    try:
        model = YOLO(args.model)
        frame = np.full((1080, 1920, 3), 90, dtype=np.uint8)
        for _ in range(3):
            model.predict(frame, imgsz=args.imgsz, device=device, verbose=False)
        n = 10
        t0 = time.perf_counter()
        for _ in range(n):
            model.predict(frame, imgsz=args.imgsz, device=device, verbose=False)
        dt = (time.perf_counter() - t0) / n
        print(f"Бенч  : YOLO predict 1920x1080, imgsz={args.imgsz}, device={device}: "
              f"{dt * 1000:.1f} мс/кадр (~{1 / dt:.1f} FPS)")
    except Exception as e:
        ok = False
        print(f"Бенч  : ОШИБКА: {type(e).__name__}: {e}")

    print("Итог   :", "ок" if ok else "есть проблемы (см. выше)")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
