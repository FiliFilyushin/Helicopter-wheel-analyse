"""Краткая сводка состояния проекта для лаунчера dist/detect_wheels.exe (JSON в stdout).

Вкладки «Разметка» и «Дообучение» лаунчера показывают по этому JSON, сколько сделано
разметки, что осталось по спискам, какой датасет собран и какие модели лежат в runs/train.

Запуск: python scripts/project_info.py
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LISTS = [
    ("pilot", "Пилот (data/pilot_frames.txt)", "data/pilot_frames.txt"),
    ("extra", "Батч 2 (data/extra_frames.txt)", "data/extra_frames.txt"),
    ("extra_yt", "Батч 3 (data/extra_frames_yt.txt)", "data/extra_frames_yt.txt"),
]


def _count_boxes(txt: Path) -> int:
    try:
        return sum(1 for line in txt.read_text(encoding="utf-8").splitlines() if line.strip())
    except Exception:
        return 0


def _list_progress(list_file: Path) -> dict:
    """Сколько кадров из списка размечено и сколько в них bbox."""
    total = done = done_boxes = 0
    try:
        for line in list_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            total += 1
            frame = Path(line).name
            vid = frame.split("_")[0]
            lab = ROOT / "data" / "labels" / vid / (frame + ".txt")
            if lab.exists():
                done += 1
                done_boxes += _count_boxes(lab)
    except FileNotFoundError:
        pass
    return {"total": total, "done": done, "done_bboxes": done_boxes}


def _run_best(run_dir: Path) -> dict | None:
    """Лучшая эпоха по mAP50-95 из results.csv запуска (если есть)."""
    results = run_dir / "results.csv"
    if not results.exists():
        return None
    try:
        rows = list(csv.DictReader(results.open(encoding="utf-8")))
    except Exception:
        return None
    if not rows or "metrics/mAP50-95(B)" not in rows[0]:
        return None
    try:
        best = max(rows, key=lambda r: float(r.get("metrics/mAP50-95(B)") or 0))
    except (TypeError, ValueError):
        return None
    def f(key: str) -> float | None:
        try:
            return round(float(best[key]), 4)
        except (TypeError, ValueError):
            return None
    return {
        "epoch": int(float(best["epoch"])),
        "mAP50": f("metrics/mAP50(B)"),
        "mAP50_95": f("metrics/mAP50-95(B)"),
        "rows": len(rows),
        "has_last": (run_dir / "weights" / "last.pt").exists(),
        "has_best": (run_dir / "weights" / "best.pt").exists(),
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    labels = list((ROOT / "data" / "labels").rglob("*.txt"))
    bboxes = sum(_count_boxes(p) for p in labels)
    labeled_videos = {p.parent.name for p in labels}

    try:
        videos = list(csv.DictReader((ROOT / "data" / "videos.csv").open(encoding="utf-8")))
    except FileNotFoundError:
        videos = []
    split_counts = {s: sum(1 for v in videos if v.get("split") == s) for s in ("train", "val", "test")}

    frames = list((ROOT / "data" / "frames").rglob("*.jpg"))
    labeled_tokens = {p.stem for p in labels}
    unlabeled = sum(1 for f in frames if f.stem not in labeled_tokens)

    drafts = list((ROOT / "data" / "draft_labels").rglob("*.txt"))
    draft_boxes = sum(_count_boxes(p) for p in drafts)

    batches = [dict(_list_progress(ROOT / rel), key=key, title=title) for key, title, rel in LISTS]

    dataset = {}
    si = ROOT / "data" / "dataset" / "split_info.json"
    if si.exists():
        try:
            j = json.loads(si.read_text(encoding="utf-8"))
            for s in ("train", "val", "test"):
                d = j.get("splits", {}).get(s, {})
                dataset[s] = {
                    "frames": d.get("images", 0),
                    "bboxes": d.get("boxes", 0),
                    "videos": len(d.get("videos", [])),
                }
        except Exception:
            pass
    dataset["built"] = (ROOT / "data" / "dataset" / "dataset.yaml").exists()

    main_dir = ROOT / "runs" / "train" / "yolo11n_640"
    runs = []
    train_root = ROOT / "runs" / "train"
    if train_root.exists():
        for d in sorted(train_root.iterdir(), key=lambda p: p.name):
            if d.is_dir():
                runs.append({"name": d.name, "best": _run_best(d)})
    model = {
        "exists": main_dir.exists(),
        "best": _run_best(main_dir),
    }
    try:
        disk_free_gb = round(shutil.disk_usage(ROOT).free / 1e9, 1)
    except Exception:
        disk_free_gb = None

    out = {
        "videos_total": len(videos),
        "videos_split": split_counts,
        "videos_with_labels": len(labeled_videos),
        "labeled_frames": len(labels),
        "bboxes": bboxes,
        "frames_total": len(frames),
        "unlabeled_frames": unlabeled,
        "batches": batches,
        "drafts": {"frames": len(drafts), "bboxes": draft_boxes},
        "dataset": dataset,
        "model": model,
        "runs": runs,
        "disk_free_gb": disk_free_gb,
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
