"""Отбор новых кадров для ручной доразметки («батч 2») по скану модели и YOLO-World.

На входе:
  - data/frame_scan.csv   (scripts/scan_frames.py: детекции модели на неразмеченных кадрах)
  - data/world_helicopter.csv (scripts/screen_world.py: где YOLO-World видит крупный вертолёт)
  - data/labels/, data/pilot_frames.txt, data/videos.csv

Логика:
  - берутся только неразмеченные кадры (нет data/labels/<vid>/<frame>.txt);
  - «колёсные» кандидаты — где модель видит хотя бы одно колесо (max_conf >= --wheel-conf);
    приоритет — уверенные детекции и кадры из пилотного списка (их уже отбирали как «крупный вертолёт»);
  - «сложные» кандидаты — где YOLO-World видит крупный вертолёт (frac_height >= 0.25), а модель колёс
    не находит (max_conf < --hard-conf): до --hard-per-video кадров на ролик, чтобы подтянуть recall;
  - внутри ролика кадры берутся с шагом не меньше --min-gap секунд (кадры 1 fps, соседние почти одинаковы);
  - квоты по роликам — пропорционально длительности с надбавкой роликам, где размечено мало кадров;
  - итог: data/extra_frames.txt (по строке "<video_id>/<frame_stem>") + отчёт outputs/extra_frames_report.csv.

Примеры:
    python scripts/select_extra_frames.py                    # ~200 кадров
    python scripts/select_extra_frames.py --total 160 --min-gap 3
    python scripts/select_extra_frames.py --dry-run          # только статистика
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", default=str(ROOT / "data" / "frame_scan.csv"))
    ap.add_argument("--world", default=str(ROOT / "data" / "world_helicopter.csv"))
    ap.add_argument("--videos-csv", default=str(ROOT / "data" / "videos.csv"))
    ap.add_argument("--labels-dir", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--pilot-file", default=str(ROOT / "data" / "pilot_frames.txt"))
    ap.add_argument("--out", default=str(ROOT / "data" / "extra_frames.txt"))
    ap.add_argument("--exclude", default=str(ROOT / "data" / "extra_skip.txt"),
                    help="файл со строками <video_id>/<frame_stem>, которые не брать (напр. кадры с самолётом); "
                         "если файла нет — не используется")
    ap.add_argument("--report", default=str(ROOT / "outputs" / "extra_frames_report.csv"))
    ap.add_argument("--total", type=int, default=200, help="сколько новых кадров отобрать всего")
    ap.add_argument("--train-share", type=float, default=0.70, help="доля кадров из train-роликов")
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--test-share", type=float, default=0.15)
    ap.add_argument("--wheel-conf", type=float, default=0.20, help="мин. max_conf, чтобы кадр считался «колёсным»")
    ap.add_argument("--hard-conf", type=float, default=0.15, help="если max_conf ниже — кадр «сложный» (модель не видит)")
    ap.add_argument("--world-min-frac", type=float, default=0.25)
    ap.add_argument("--world-min-conf", type=float, default=0.25)
    ap.add_argument("--hard-per-video", type=int, default=2, help="макс. «сложных» кадров на ролик")
    ap.add_argument("--gap-train", type=float, default=3.0, help="мин. интервал между кадрами одного ролика (с), train")
    ap.add_argument("--gap-eval", type=float, default=4.0, help="то же для val/test")
    ap.add_argument("--max-per-video-train", type=int, default=18)
    ap.add_argument("--max-per-video-eval", type=int, default=10)
    ap.add_argument("--min-per-video", type=int, default=3)
    ap.add_argument("--videos", nargs="*", default=None,
                    help="учитывать только эти video_id (напр., только новые ролики батча 3)")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> int:
    _utf8_stdout()
    args = parse_args()

    scan_path = Path(args.scan)
    if not scan_path.exists():
        print(f"Нет файла скана: {scan_path} (сначала: python scripts/scan_frames.py)")
        return 1

    labels_root = Path(args.labels_dir)
    # --- видео и метаданные ---
    videos: dict[str, dict] = {}
    with open(args.videos_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            videos[r["video_id"]] = r
    labels_count = {vid: len(list((labels_root / vid).glob("*.txt"))) for vid in videos}

    # --- неразмеченные пилотные кадры ---
    pilot: set[str] = set()
    pf = Path(args.pilot_file)
    if pf.exists():
        for line in pf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "/" in line:
                pilot.add(line)

    # --- крупный вертолёт по YOLO-World ---
    world: dict[str, dict] = {}
    wp = Path(args.world)
    if wp.exists():
        with open(wp, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if float(r["frac_height"]) >= args.world_min_frac and float(r["conf"]) >= args.world_min_conf:
                    world[f"{r['video_id']}/{r['frame']}"] = r

    excluded: set[str] = set()
    ep = Path(args.exclude) if args.exclude else None
    if ep is not None and ep.exists():
        for line in ep.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "/" in line and not line.startswith("#"):
                excluded.add(line)

    # --- скан модели ---
    cands_by_video: dict[str, list[dict]] = defaultdict(list)
    share_note = ""
    if args.videos:
        wanted = set()
        all_ids = list(videos)
        for v in args.videos:
            match = [x for x in all_ids if x == v or x.startswith(v)]
            wanted.update(match or [v])
        videos = {v: r for v, r in videos.items() if v in wanted}
        share_note = f" | только ролики: {len(videos)}"
    n_scan = 0
    n_excl = 0
    with open(scan_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["video_id"] not in videos:
                continue
            key = f"{r['video_id']}/{r['frame']}"
            if (labels_root / r["video_id"] / f"{r['frame']}.txt").exists():
                continue
            if key in excluded:
                n_excl += 1
                continue
            n_scan += 1
            w = world.get(key)
            c = {
                "vid": r["video_id"], "split": r["split"], "frame": r["frame"],
                "t": float(r["time_sec"] or 0.0),
                "max_conf": float(r["max_conf"] or 0.0),
                "n_det": int(r["n_det"] or 0), "n_015": int(r["n_015"] or 0), "n_030": int(r["n_030"] or 0),
                "side": float(r["max_side_frac"] or 0.0),
                "in_pilot": key in pilot,
                "world_frac": float(w["frac_height"]) if w else 0.0,
                "world_conf": float(w["conf"]) if w else 0.0,
            }
            is_wheel = c["max_conf"] >= args.wheel_conf and 0.01 <= c["side"] <= 0.60
            is_hard = (w is not None) and c["max_conf"] < args.hard_conf and key not in pilot
            c["kind"] = "wheel" if is_wheel else ("hard" if is_hard else "")
            if not c["kind"]:
                continue
            # score: уверенность + число колёс + бонусы за пилотный кадр / крупный вертолёт
            score = c["max_conf"] + 0.05 * min(c["n_015"], 4)
            if c["in_pilot"]:
                score += 0.12
            if w is not None:
                score += 0.08 * min(1.0, c["world_frac"] / 0.5)
            c["score"] = score
            cands_by_video[c["vid"]].append(c)

    # --- сплиты и квоты ---
    shares = {"train": args.train_share, "val": args.val_share, "test": args.test_share}
    total_share = sum(shares.values()) or 1.0
    split_target = {s: int(round(args.total * shares[s] / total_share)) for s in shares}
    splits_of = {vid: (videos[vid].get("split") or "train") for vid in videos}

    out_rows: list[dict] = []
    for split, target in split_target.items():
        if target <= 0:
            continue  # сплит не участвует (напр., доли 1/0/0 для новых роликов train)
        vids = [v for v in videos if splits_of[v] == split]
        if not vids:
            continue
        max_per = args.max_per_video_train if split == "train" else args.max_per_video_eval
        gap = args.gap_train if split == "train" else args.gap_eval
        # вес ролика: длительность с надбавкой за дефицит разметки
        weights = {}
        for v in vids:
            dur = float(videos[v].get("duration_sec") or 1.0)
            lab = labels_count.get(v, 0)
            bonus = 1.45 if lab <= 4 else (1.15 if lab < 10 else 1.0)
            weights[v] = (dur ** 0.6) * bonus
        wsum = sum(weights.values()) or 1.0
        caps = {}
        for v in vids:
            q = target * weights[v] / wsum
            caps[v] = max(args.min_per_video, min(max_per, int(round(q))))
            if not cands_by_video.get(v):
                caps[v] = 0

        chosen: dict[str, list[dict]] = defaultdict(list)

        def fits(v: str, t: float) -> bool:
            return all(abs(t - c["t"]) >= gap for c in chosen[v])

        def pick(c_list: list[dict], count_by_cap: bool = True) -> int:
            got = 0
            for c in sorted(c_list, key=lambda x: -x["score"]):
                v = c["vid"]
                if count_by_cap and len(chosen[v]) >= caps[v]:
                    continue
                if not fits(v, c["t"]):
                    continue
                chosen[v].append(c)
                got += 1
            return got

        # 1) «колёсные» кадры (сначала все, что влезают в квоты)
        wheel_all = [c for v in vids for c in cands_by_video.get(v, []) if c["kind"] == "wheel"]
        pick(wheel_all)

        # 2) «сложные» кадры (крупный вертолёт, модель колёс не видит) — не больше hard_per_video на ролик
        hard_added = 0
        for v in vids:
            hards = sorted([c for c in cands_by_video.get(v, []) if c["kind"] == "hard"], key=lambda x: -x["score"])
            added = 0
            for c in hards:
                if added >= args.hard_per_video or len(chosen[v]) >= caps[v] + args.hard_per_video:
                    break
                if fits(v, c["t"]):
                    chosen[v].append(c)
                    added += 1
                    hard_added += 1

        # 3) если недобор до target — добираем колёсными кадрами сверх квоты ролика (до max_per + 4)
        got = sum(len(v) for v in chosen.values())
        if got < target:
            extra_pool = [c for v in vids for c in cands_by_video.get(v, []) if c["kind"] == "wheel"]
            for c in sorted(extra_pool, key=lambda x: -x["score"]):
                if got >= target:
                    break
                v = c["vid"]
                if len(chosen[v]) >= max_per + 4:
                    continue
                if any(abs(c["t"] - x["t"]) < gap for x in chosen[v]):
                    continue
                chosen[v].append(c)
                got += 1

        for v in vids:
            for c in sorted(chosen[v], key=lambda x: x["t"]):
                out_rows.append(c)

        print(f"{split:5s}: цель {target:3d} | отобрано {sum(len(v) for v in chosen.values()):3d} | "
              f"роликов с кадрами {sum(1 for v in chosen if chosen[v])}/{len(vids)} | "
              f"колёсных кандидатов {sum(1 for c in wheel_all if c['kind']=='wheel'):4d} | сложных добавлено {hard_added}")

    # --- отчёт ---
    print(f"\nСкан: {n_scan} неразмеченных кадров | исключено по списку: {n_excl} | отобрано: {len(out_rows)}")
    print(f"{'video':12s} {'split':5s} {'разм.':>5s} {'канд.':>5s} {'отобр.':>6s}  (wheel / hard / pilot)")
    by_v = defaultdict(list)
    for c in out_rows:
        by_v[c["vid"]].append(c)
    for v in sorted(videos, key=lambda x: (splits_of[x], x)):
        if not (labels_count.get(v, 0) or by_v.get(v) or cands_by_video.get(v)):
            continue
        got = by_v.get(v, [])
        nw = sum(1 for c in got if c["kind"] == "wheel")
        nh = sum(1 for c in got if c["kind"] == "hard")
        npil = sum(1 for c in got if c["in_pilot"])
        kind = "  [НЕТ МЕТОК]" if labels_count.get(v, 0) == 0 else ""
        print(f"{v[:12]:12s} {splits_of[v]:5s} {labels_count.get(v,0):5d} {len(cands_by_video.get(v,[])):5d} "
              f"{len(got):6d}  ({nw} / {nh} / {npil}){kind}")

    if args.dry_run:
        print("\n--dry-run: файлы не записаны")
        return 0

    out_path = Path(args.out)
    out_path.write_text("\n".join(f"{c['vid']}/{c['frame']}" for c in out_rows) + "\n", encoding="utf-8")
    rep = Path(args.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    with rep.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "split", "frame", "time_sec", "kind", "in_pilot",
                                          "max_conf", "n_det", "n_015", "n_030", "side_frac", "world_frac"])
        w.writeheader()
        for c in sorted(out_rows, key=lambda x: (x["split"], x["vid"], x["t"])):
            w.writerow({"video_id": c["vid"], "split": c["split"], "frame": c["frame"], "time_sec": c["t"],
                        "kind": c["kind"], "in_pilot": int(c["in_pilot"]), "max_conf": c["max_conf"],
                        "n_det": c["n_det"], "n_015": c["n_015"], "n_030": c["n_030"],
                        "side_frac": c["side"], "world_frac": c["world_frac"]})
    print(f"\nСписок кадров для разметки: {out_path} ({len(out_rows)} кадров)")
    print(f"Отчёт: {rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
