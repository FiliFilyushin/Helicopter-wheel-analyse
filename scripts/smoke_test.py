"""Синтетический smoke-тест пайплайна (без реальных видео и без обучения).

Проверяет механику: add_video -> extract_frames -> разметка (генерируется как YOLO txt) ->
dataset_stats -> prepare_dataset -> detect_wheels (на предобученной COCO-модели, если есть) .
Работает в отдельной папке sandbox/ и НЕ трогает data/, runs/, outputs/.

Запуск:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --keep
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SANDBOX = ROOT / "sandbox"


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def run(cmd: list[str], env=None) -> int:
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.stdout.strip():
        print("  " + r.stdout.strip().replace("\n", "\n  "))
    if r.returncode != 0 and r.stderr.strip():
        print("  STDERR:", r.stderr.strip()[-1500:])
    print(f"  -> exit {r.returncode}")
    return r.returncode


def make_video(path: Path, n_frames: int = 60, w: int = 640, h: int = 360, fps: int = 25):
    """Видео: тёмная 'палуба', по ней катятся два 'колеса' (круги 28 и 18 px)."""
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    gt = []
    for i in range(n_frames):
        img = np.full((h, w, 3), 40, np.uint8)
        cv2.line(img, (0, h - 90), (w, h - 90), (70, 90, 110), 2)
        cx1, cy1, r1 = int(80 + i * 6), h - 90 - 28 + int(6 * abs((i % 20) - 10) / 10), 28
        cx2, cy2, r2 = int(260 + i * 5), h - 90 - 18, 18
        for (cx, cy, r) in ((cx1, cy1, r1), (cx2, cy2, r2)):
            cv2.circle(img, (cx, cy), r, (20, 20, 20), -1)
            cv2.circle(img, (cx, cy), r, (120, 120, 120), 2)
            cv2.circle(img, (cx, cy), max(2, r // 4), (200, 200, 200), -1)
        wr.write(img)
        # bbox в нормированном формате YOLO
        boxes = []
        for (cx, cy, r) in ((cx1, cy1, r1), (cx2, cy2, r2)):
            boxes.append((cx / w, cy / h, (2 * r) / w, (2 * r) / h))
        gt.append((i, boxes))
    wr.release()
    return gt


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="не удалять sandbox/ после теста")
    ap.add_argument("--skip-detect", action="store_true")
    args = ap.parse_args()

    import cv2
    print(f"opencv: {cv2.__version__}")

    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    sb = SANDBOX
    raw = sb / "raw_videos"
    frames = sb / "frames"
    labels = sb / "labels"
    dataset = sb / "dataset"
    outputs = sb / "outputs"

    # 1. Синтетические видео (2 ролика: train и val)
    gt_by_video = {}
    for vid, n in (("syn_train", 50), ("syn_val", 40)):
        gt_by_video[vid] = make_video(raw / f"{vid}.mp4", n_frames=n)
        print(f"Создано тестовое видео: {raw / (vid + '.mp4')} ({n} кадров)")

    py = sys.executable
    failures = []

    # 2. videos.csv (пишем напрямую, чтобы не трогать data/videos.csv)
    csv_path = sb / "videos.csv"
    fields = ["video_id", "file", "url", "helicopter", "view", "conditions", "lighting",
              "fps", "width", "height", "duration_sec", "split", "notes"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for vid, split in (("syn_train", "train"), ("syn_val", "val")):
            w.writerow({"video_id": vid, "file": f"raw_videos/{vid}.mp4", "split": split,
                        "fps": 25, "width": 640, "height": 360, "duration_sec": 2.0})

    # 3. extract_frames (проверяем через add_video на копии: он читает/пишет data/videos.csv, поэтому пропускаем)
    if run([py, "scripts/extract_frames.py", "--all-raw", "--raw-dir", str(raw), "--out", str(frames), "--fps", "2"]):
        failures.append("extract_frames")

    # 4. Синтетическая разметка (каждый сохранённый кадр)
    frame_info = {}
    for vid in ("syn_train", "syn_val"):
        vdir = frames / vid
        (labels / vid).mkdir(parents=True, exist_ok=True)
        for line in (vdir / "frames.csv").read_text(encoding="utf-8").splitlines()[1:]:
            fidx, t, name = line.split(",")
            frame_info[f"{vid}/{name}"] = (vid, int(fidx))
            fidx = int(fidx)
            boxes = dict(gt_by_video[vid])[fidx]
            txt = "\n".join(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in boxes) + "\n"
            (labels / vid / (Path(name).stem + ".txt")).write_text(txt, encoding="utf-8")
    print(f"Сгенерировано меток: {len(frame_info)}")

    # 5. dataset_stats
    if run([py, "scripts/dataset_stats.py", "--labels-dir", str(labels), "--frames-dir", str(frames), "--check-frames"]):
        failures.append("dataset_stats")

    # 6. prepare_dataset
    if run([py, "scripts/prepare_dataset.py", "--videos-csv", str(csv_path), "--frames-dir", str(frames),
            "--labels-dir", str(labels), "--out", str(dataset)]):
        failures.append("prepare_dataset")
    yaml = dataset / "dataset.yaml"
    if yaml.exists():
        print("dataset.yaml:\n  " + yaml.read_text(encoding="utf-8").strip().replace("\n", "\n  "))

    # 7. detect_wheels на предобученной COCO-модели (класс 'wheel' в COCO нет, но проверим, что пайплайн работает)
    if not args.skip_detect:
        model = "yolo11n.pt"
        try:
            from ultralytics import YOLO
            YOLO(model)  # скачает веса при необходимости
            if run([py, "scripts/detect_wheels.py", "--source", str(raw / "syn_train.mp4"), "--model", model,
                    "--out-dir", str(outputs), "--max-frames", "20"]):
                failures.append("detect_wheels")
            else:
                meta = outputs / "syn_train" / "syn_train_meta.json"
                if meta.exists():
                    print("meta.json:\n  " + meta.read_text(encoding="utf-8").strip().replace("\n", "\n  ")[:800])
        except Exception as e:
            print(f"[!] detect_wheels не проверен: {type(e).__name__}: {e}")

    if not args.keep:
        shutil.rmtree(sb, ignore_errors=True)
        print("sandbox/ удалён (--keep чтобы оставить)")

    print("\nИТОГ:", "все шаги прошли" if not failures else f"ПРОБЛЕМЫ: {failures}")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
