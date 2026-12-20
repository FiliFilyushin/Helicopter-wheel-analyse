"""Импорт разметки из экспорта Label Studio (формат YOLO) в data/labels/<video_id>/.

Label Studio: проект -> Export -> YOLO -> zip.
Ожидается, что в архиве есть папка labels/ с .txt (имя = имя кадра без расширения, напр. mi8_01_f000150.txt)
и, опционально, classes.txt.

Примеры:
    python scripts/import_labels.py --export "C:/Downloads/labelstudio-export.zip"
    python scripts/import_labels.py --export path/to/export_dir --overwrite
    python scripts/import_labels.py --export export.zip --dry-run
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data" / "frames"
LABELS_DIR = ROOT / "data" / "labels"


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _locate(root: Path):
    """Ищем папку labels и файл classes.txt в распакованном экспорте."""
    labels_dir = None
    for cand in [root / "labels", root]:
        if cand.is_dir() and any(cand.glob("*.txt")):
            labels_dir = cand
            break
    if labels_dir is None:
        for p in root.rglob("labels"):
            if p.is_dir() and any(p.glob("*.txt")):
                labels_dir = p
                break
    classes = None
    for cand in list(root.rglob("classes.txt")) + list(root.rglob("notes.json")):
        if cand.is_file():
            classes = cand
            break
    return labels_dir, classes


def _video_id_from_stem(stem: str, known: set[str]) -> str | None:
    if stem in known:
        return stem
    # формат <video_id>_f<digits>
    if "_f" in stem:
        vid = stem.rsplit("_f", 1)[0]
        if vid in known:
            return vid
    # Label Studio может добавить суффикс/префикс: ищем самое длинное совпадение
    for vid in sorted(known, key=len, reverse=True):
        if stem == vid or stem.startswith(vid + "_f"):
            return vid
    return None


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="zip-архив или папка экспорта YOLO из Label Studio")
    ap.add_argument("--overwrite", action="store_true", help="перезаписывать существующие метки")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    exp = Path(args.export)
    if not exp.exists():
        print(f"Не найден экспорт: {exp}")
        return 1

    known = {p.name for p in FRAMES_DIR.iterdir() if p.is_dir()} if FRAMES_DIR.exists() else set()
    if not known:
        print("В data/frames нет нарезанных кадров. Сначала выполните scripts/extract_frames.py")
        return 1

    tmp_ctx = None
    if exp.is_file() and exp.suffix.lower() == ".zip":
        tmp_ctx = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(exp) as z:
            z.extractall(tmp_ctx.name)
        root = Path(tmp_ctx.name)
    else:
        root = exp

    labels_dir, classes_file = _locate(root)
    if labels_dir is None:
        print(f"В экспорте не найдена папка labels с .txt: {exp}")
        return 1

    if classes_file and classes_file.name == "classes.txt":
        classes = [c.strip() for c in classes_file.read_text(encoding="utf-8").splitlines() if c.strip()]
        print(f"Классы в экспорте: {classes}")
        if classes and classes[0] != "wheel":
            print(f"[!] Первый класс не 'wheel', а '{classes[0]}'. Проверьте, что размечен только класс wheel.")

    copied, skipped_exist, unmatched, bad = 0, 0, [], 0
    for txt in sorted(labels_dir.glob("*.txt")):
        stem = txt.stem
        vid = _video_id_from_stem(stem, known)
        if vid is None:
            unmatched.append(txt.name)
            continue
        dst = LABELS_DIR / vid / f"{stem}.txt"
        lines = []
        for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            try:
                cls = int(float(p[0]))
                vals = [float(x) for x in p[1:]]
            except ValueError:
                bad += 1
                continue
            if cls != 0:
                bad += 1
                continue
            lines.append("0 " + " ".join(f"{v:.6f}" for v in vals))
        if dst.exists() and not args.overwrite:
            skipped_exist += 1
            continue
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        copied += 1

    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    print(f"Импортировано меток: {copied}" + (" (dry-run)" if args.dry_run else ""))
    print(f"Пропущено (уже есть, см. --overwrite): {skipped_exist}")
    if bad:
        print(f"Пропущено строк с неверным классом/форматом: {bad}")
    if unmatched:
        print(f"[!] Не сопоставлено с кадрами: {len(unmatched)} (например: {unmatched[:5]})")
        print("    Проверьте, что имена кадров в Label Studio совпадают с data/frames/<video_id>/<video_id>_fXXXXXX.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
