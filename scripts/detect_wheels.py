"""Детекция и трекинг колёс вертолёта: видеофайл или поток (камера / RTSP).

Что делает:
  1) находит колёса YOLO-моделью (низкий порог conf, чтобы не терять слабые детекции);
  2) присваивает каждому колесу стабильный id (BoT-SORT с компенсацией движения камеры,
     configs/botsort_wheels.yaml) и отбрасывает боксы, не привязанные ни к одному треку
     (это ложные срабатывания на палубе/интерьере);
  3) отбрасывает короткие/слабые треки (фильтр по длине и уверенности: палуба без вертолёта,
     кабина, блики не доживают до min-track-frames кадров или не проходят порог conf;
     крупные bbox — элементы кабины, ящики — требуют более высокой медианной уверенности);
  4) сглаживает центр каждого колеса (фильтр One-Euro);
  5) для файлов дополнительно интерполирует короткие пропуски (окклюзия, размытие);
  6) сохраняет размеченное видео, CSV с координатами центров и meta.json.

Примеры:
    # офлайн-видео (настройки фильтра по умолчанию)
    python scripts/detect_wheels.py --source data/raw_videos/mi8_01.mp4 --model runs/train/yolo11n_640/weights/best.pt

    # максимальный recall на мелких колёсах (TTA, ~2x медленнее)
    python scripts/detect_wheels.py --source video.mp4 --augment

    # без TTA (быстрее)
    python scripts/detect_wheels.py --source video.mp4 --no-augment

    # веб-камера / RTSP / видео без сохранения видеофайла
    python scripts/detect_wheels.py --source 0 --show
    python scripts/detect_wheels.py --source rtsp://user:pass@192.168.1.10:554/stream1 --no-video

    # быстрый прогон без трекинга/сглаживания (все детекции, без фильтра треков)
    python scripts/detect_wheels.py --source video.mp4 --no-track --no-smooth

CSV: frame, time_sec, wheel_id, x, y, raw_x, raw_y, x1, y1, x2, y2, conf, origin
     x, y — итоговый центр (сглаженный для origin=detected, линейный для origin=interpolated)
     raw_x, raw_y — несглаженный центр bbox
     origin — detected | interpolated
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STREAM_PREFIXES = ("rtsp://", "http://", "https://", "rtmp://", "udp://", "tcp://")
CSV_FIELDS = ["frame", "time_sec", "wheel_id", "x", "y", "raw_x", "raw_y",
              "x1", "y1", "x2", "y2", "conf", "origin"]


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class OneEuroFilter:
    """One-Euro filter (Casiez et al., 2012): убирает дрожание, но не тормозит резкие движения."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self.x_prev is None or self.t_prev is None:
            self.x_prev, self.t_prev, self.dx_prev = float(x), float(t), 0.0
            return float(x)
        dt = t - self.t_prev
        if dt <= 1e-6:
            dt = 1e-3
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, float(t)
        return x_hat


def interpolate_rows(rows: list[dict], max_gap: int) -> list[dict]:
    """Линейная интерполяция пропусков внутри треков (только между двумя детекциями)."""
    if max_gap <= 0:
        return []
    by_track: dict[int, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        if r["origin"] == "detected" and int(r["wheel_id"]) >= 0:
            by_track[int(r["wheel_id"])][int(r["frame"])] = r
    added = []
    for tid, fr in by_track.items():
        frames = sorted(fr)
        for a, b in zip(frames, frames[1:]):
            gap = b - a
            if gap <= 1 or gap - 1 > max_gap:
                continue
            ra, rb = fr[a], fr[b]
            for k in range(1, gap):
                w = k / gap
                lerp = lambda key: float(ra[key]) + (float(rb[key]) - float(ra[key])) * w
                added.append({
                    "frame": a + k,
                    "time_sec": float(ra["time_sec"]) + (float(rb["time_sec"]) - float(ra["time_sec"])) * w,
                    "wheel_id": tid,
                    "x": lerp("x"), "y": lerp("y"),
                    "raw_x": "", "raw_y": "",
                    "x1": lerp("x1"), "y1": lerp("y1"), "x2": lerp("x2"), "y2": lerp("y2"),
                    "conf": "", "origin": "interpolated",
                })
    return added


def track_is_valid(hits: int, confs: list[float], min_frames: int, min_conf: float, strong_conf: float,
                   side_frac: float = 0.0, large_frac: float = 0.10, large_conf: float = 0.75,
                   mid_frac: float = 0.07, mid_conf: float = 0.60) -> bool:
    """Годится ли трек как колесо: достаточно длинный и достаточно уверенный.

    Короткие/слабые треки — это, как правило, ложные срабатывания (палуба, интерьер кабины),
    а настоящие колёса либо держатся долго, либо имеют уверенные пики (max conf).

    side_frac — медианный размер bbox трека (max(w, h) / высота кадра). Крупные объекты
    (элементы кабины, ящики на палубе) требуют более высокой медианной уверенности:
      side_frac > large_frac -> med >= large_conf (сильный пик не спасает);
      side_frac > mid_frac   -> med >= mid_conf.
    При side_frac = 0 (размер неизвестен) работают только пороги min_conf / strong_conf.
    """
    if min_frames <= 0:
        return True
    if hits < min_frames or not confs:
        return False
    s = sorted(confs)
    med = s[len(s) // 2]
    if side_frac > 0:
        if side_frac > large_frac:
            return med >= large_conf
        if side_frac > mid_frac:
            return med >= mid_conf
    return med >= min_conf or s[-1] >= strong_conf


class TrackQuality:
    """Онлайн-фильтр качества треков (для потока): трек считается подтверждённым,
    когда набрал min_frames детекций и проходит порог по медиане/максимуму conf
    и по размеру bbox."""

    def __init__(self, min_frames: int, min_conf: float, strong_conf: float,
                 large_frac: float = 0.10, large_conf: float = 0.75,
                 mid_frac: float = 0.07, mid_conf: float = 0.60):
        self.min_frames = int(min_frames)
        self.min_conf = float(min_conf)
        self.strong_conf = float(strong_conf)
        self.large_frac = float(large_frac)
        self.large_conf = float(large_conf)
        self.mid_frac = float(mid_frac)
        self.mid_conf = float(mid_conf)
        self.confs: dict[int, list[float]] = defaultdict(list)
        self.sides: dict[int, list[float]] = defaultdict(list)
        self._confirmed: dict[int, bool] = {}

    def update(self, tid: int, conf: float, side_frac: float = 0.0) -> None:
        if self.min_frames <= 0 or tid < 0:
            return
        cs = self.confs[tid]
        cs.append(float(conf))
        if side_frac > 0:
            self.sides[tid].append(float(side_frac))
        if len(cs) < self.min_frames:
            self._confirmed[tid] = False
        elif not self._confirmed.get(tid):
            ss = sorted(self.sides[tid]) if self.sides[tid] else []
            sf = ss[len(ss) // 2] if ss else 0.0
            self._confirmed[tid] = track_is_valid(len(cs), cs, self.min_frames, self.min_conf, self.strong_conf,
                                                  sf, self.large_frac, self.large_conf,
                                                  self.mid_frac, self.mid_conf)

    def confirmed(self, tid: int) -> bool:
        if self.min_frames <= 0 or tid < 0:
            return True
        return self._confirmed.get(tid, False)


def filter_tracks(rows: list[dict], min_frames: int, min_conf: float, strong_conf: float,
                  frame_h: float = 0.0, large_frac: float = 0.10, large_conf: float = 0.75,
                  mid_frac: float = 0.07, mid_conf: float = 0.60):
    """Офлайн-фильтр: убирает строки треков, не прошедших track_is_valid.
    Возвращает (оставленные_строки, сколько_строк_отброшено, сколько_треков_отброшено)."""
    if min_frames <= 0:
        return rows, 0, 0
    confs: dict[int, list[float]] = defaultdict(list)
    sides: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        tid = int(r["wheel_id"])
        if tid >= 0 and r["origin"] == "detected" and r["conf"] != "":
            confs[tid].append(float(r["conf"]))
            sides[tid].append(max(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"])))
    keep = set()
    for tid, cs in confs.items():
        ss = sorted(sides[tid])
        side_frac = (ss[len(ss) // 2] / frame_h) if (frame_h and ss) else 0.0
        if track_is_valid(len(cs), cs, min_frames, min_conf, strong_conf,
                          side_frac, large_frac, large_conf, mid_frac, mid_conf):
            keep.add(tid)
    kept = [r for r in rows if int(r["wheel_id"]) < 0 or int(r["wheel_id"]) in keep]
    return kept, len(rows) - len(kept), len(confs) - len(keep)


def draw_frame(cv2, frame, drows, frame_idx: int, t: float, header: str):
    img = frame.copy()
    for r in drows:
        detected = r["origin"] == "detected"
        color = (0, 220, 0) if detected else (0, 165, 255)
        x1, y1 = int(round(float(r["x1"]))), int(round(float(r["y1"])))
        x2, y2 = int(round(float(r["x2"]))), int(round(float(r["y2"])))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cx, cy = int(round(float(r["x"]))), int(round(float(r["y"])))
        cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)
        if detected and r["conf"] != "":
            label = f"id={r['wheel_id']} {float(r['conf']):.2f}"
        else:
            label = f"id={r['wheel_id']} (interp)"
        cv2.putText(img, label, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    hud = f"frame {frame_idx} | t={t:.2f}s | wheels: {len(drows)} | {header}"
    cv2.putText(img, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="видеофайл, папка/поток: путь, индекс камеры (0) или URL (rtsp://...)")
    ap.add_argument("--model", default=str(ROOT / "runs" / "train" / "yolo11n_640" / "weights" / "best.pt"),
                    help=".pt (или .onnx/.engine) с весами модели")
    ap.add_argument("--conf", type=float, default=0.05,
                    help="порог детекций; по умолчанию 0.05, чтобы слабые детекции (0.05..0.20) "
                         "продолжали существующие треки (новые треки заводятся от new_track_thresh в трекере)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None,
                    help="TTA (test-time augmentation) при инференсе: заметно выше recall на мелких колёсах, "
                         "~2x медленнее. По умолчанию включено для офлайн-видео и выключено для потока "
                         "(реальное время); принудительно: --augment / --no-augment")
    ap.add_argument("--device", default="", help="'' = авто (GPU если есть), '0', 'cpu'")
    ap.add_argument("--no-track", action="store_true", help="без трекера (id не присваиваются, -1)")
    ap.add_argument("--tracker", default=str(ROOT / "configs" / "botsort_wheels.yaml"),
                    help="конфиг трекера (по умолчанию configs/botsort_wheels.yaml: BoT-SORT + компенсация движения камеры)")
    ap.add_argument("--keep-untracked", action="store_true",
                    help="оставлять детекции, не привязанные трекером (id=-1). По умолчанию они отбрасываются: "
                         "это обычно ложные срабатывания на палубе/интерьере")
    ap.add_argument("--min-track-frames", type=int, default=12,
                    help="мин. число кадров с детекцией, чтобы трек считался колесом (0 = без фильтра)")
    ap.add_argument("--min-track-conf", type=float, default=0.50,
                    help="мин. медианная уверенность трека (иначе трек отбрасывается; "
                         "на мелких колёсах модель уверена слабее, поэтому порог умеренный)")
    ap.add_argument("--strong-conf", type=float, default=0.75,
                    help="если у трека был хоть один кадр с conf >= этого порога, трек остаётся даже при низкой медиане "
                         "(для мелких/средних bbox; крупные проверяются отдельно)")
    ap.add_argument("--large-box-frac", type=float, default=0.10,
                    help="bbox с медианной стороной > этой доли высоты кадра считается крупным (ящик, элемент кабины)")
    ap.add_argument("--large-box-conf", type=float, default=0.75,
                    help="мин. медианная уверенность для крупного bbox (сильный пик не спасает)")
    ap.add_argument("--mid-box-frac", type=float, default=0.07,
                    help="bbox с медианной стороной > этой доли высоты кадра считается средним")
    ap.add_argument("--mid-box-conf", type=float, default=0.60,
                    help="мин. медианная уверенность для среднего bbox")
    ap.add_argument("--no-smooth", action="store_true", help="не сглаживать центр")
    ap.add_argument("--min-cutoff", type=float, default=1.0, help="One-Euro: сила сглаживания (меньше = глаже)")
    ap.add_argument("--beta", type=float, default=0.05, help="One-Euro: реакция на быстрые движения (больше = отзывчивее)")
    ap.add_argument("--d-cutoff", type=float, default=1.0)
    ap.add_argument("--max-gap", type=int, default=15, help="макс. пропуск (кадров) для интерполяции; 0 = выкл (только файлы)")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--no-video", action="store_true", help="не сохранять размеченное видео")
    ap.add_argument("--no-csv", action="store_true", help="не сохранять CSV")
    ap.add_argument("--show", action="store_true", help="показывать окно (q — выход)")
    ap.add_argument("--max-frames", type=int, default=None)
    return ap.parse_args()


def main() -> int:
    _utf8_stdout()
    args = parse_args()

    import cv2
    import torch

    model_path = Path(args.model)
    # короткие имена предобученных весов (yolo11n.pt и т.п.) Ultralytics скачает сам
    auto_download = model_path.name.startswith("yolo") and model_path.suffix == ".pt" and len(model_path.parts) == 1
    if not model_path.exists() and not auto_download:
        print(f"Модель не найдена: {model_path}")
        print("Обучите модель (scripts/train.py) или укажите --model путь/к/best.pt")
        return 1

    device = args.device
    if device == "":
        device = "0" if torch.cuda.is_available() else "cpu"

    try:
        from ultralytics import YOLO
        model = YOLO(str(args.model))
    except Exception as e:
        print(f"Не удалось загрузить модель: {type(e).__name__}: {e}")
        return 1

    is_stream = args.source.isdigit() or args.source.lower().startswith(STREAM_PREFIXES)
    cap_src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(cap_src)
    if args.source.isdigit() and sys.platform.startswith("win"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"Не удалось открыть источник: {args.source}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not (0.1 < fps < 1000):
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    stem = "stream" if is_stream else Path(args.source).stem
    out_dir = Path(args.out_dir) if is_stream else Path(args.out_dir) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{stem}_annotated.mp4"
    csv_path = out_dir / f"{stem}_tracks.csv"
    meta_path = out_dir / f"{stem}_meta.json"

    save_video = (not args.no_video) and ((not is_stream) or args.show)
    if args.no_video:
        save_video = False
    save_csv = not args.no_csv
    use_track = not args.no_track
    smooth = use_track and not args.no_smooth
    # в потоке интерполяция «задним числом» невозможна
    max_gap = 0 if is_stream else args.max_gap
    # TTA: по умолчанию для файлов (качество важнее скорости), для потока — выключено
    use_tta = (not is_stream) if args.augment is None else bool(args.augment)

    writer = None
    if save_video and width > 0 and height > 0:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            print(f"[!] не удалось открыть VideoWriter: {video_path} — видео не будет сохранено")
            writer = None

    csv_file = None
    csv_writer = None
    if save_csv and is_stream:
        csv_file = csv_path.open("w", encoding="utf-8", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        csv_writer.writeheader()

    filters: dict[int, tuple[OneEuroFilter, OneEuroFilter]] = {}
    last_seen: dict[int, int] = {}
    rows: list[dict] = []            # только для офлайн-режима
    min_frames = args.min_track_frames if use_track else 0
    quality = TrackQuality(min_frames, args.min_track_conf, args.strong_conf,
                           args.large_box_frac, args.large_box_conf, args.mid_box_frac, args.mid_box_conf)
    pending: deque = deque()         # буфер кадров потока, пока трек не подтверждён
    stream_stop = False
    untracked_dropped = 0
    dropped_rows = 0
    dropped_tracks = 0

    frame_idx = 0
    processed = 0
    detected_frames = 0
    total_dets = 0
    infer_time = 0.0
    tracks_seen: set[int] = set()
    t_start = time.perf_counter()

    def emit_stream(img_frame, fi: int, ts: float, dets: list[dict]) -> None:
        nonlocal total_dets, detected_frames, stream_stop
        kept = [r for r in dets if quality.confirmed(int(r["wheel_id"]))]
        if kept:
            detected_frames += 1
        total_dets += len(kept)
        for r in kept:
            if int(r["wheel_id"]) >= 0:
                tracks_seen.add(int(r["wheel_id"]))
        if csv_writer is not None:
            for r in kept:
                csv_writer.writerow(r)
            csv_file.flush()
        if writer is not None or args.show:
            img = draw_frame(cv2, img_frame, kept, fi, ts, f"det={len(kept)} | {Path(args.model).name}")
            if args.show:
                cv2.imshow("wheels", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stream_stop = True
            if writer is not None:
                writer.write(img)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = (time.perf_counter() - t_start) if is_stream else (frame_idx / fps)

            t_inf = time.perf_counter()
            if use_track:
                res = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, iou=args.iou,
                                  imgsz=args.imgsz, augment=use_tta, device=device, verbose=False)[0]
            else:
                res = model.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                                    augment=use_tta, device=device, verbose=False)[0]
            infer_time += time.perf_counter() - t_inf

            drows = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                ids = None
                if use_track and res.boxes.id is not None:
                    ids = res.boxes.id.cpu().numpy().astype(int)
                for k in range(len(xyxy)):
                    x1, y1, x2, y2 = (float(v) for v in xyxy[k])
                    c = float(confs[k])
                    tid = int(ids[k]) if ids is not None else -1
                    if use_track and tid < 0 and not args.keep_untracked:
                        untracked_dropped += 1
                        continue
                    if use_track and tid >= 0:
                        side_frac = (max(x2 - x1, y2 - y1) / height) if height > 0 else 0.0
                        quality.update(tid, c, side_frac)
                    raw_x, raw_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    x, y = raw_x, raw_y
                    if smooth and tid >= 0:
                        prev = last_seen.get(tid)
                        if prev is None or (frame_idx - prev) > int(round(fps)):
                            filters[tid] = (OneEuroFilter(args.min_cutoff, args.beta, args.d_cutoff),
                                            OneEuroFilter(args.min_cutoff, args.beta, args.d_cutoff))
                        fx, fy = filters[tid]
                        x, y = fx(raw_x, t), fy(raw_y, t)
                        last_seen[tid] = frame_idx
                    row = {
                        "frame": frame_idx, "time_sec": round(t, 4), "wheel_id": tid,
                        "x": round(x, 2), "y": round(y, 2),
                        "raw_x": round(raw_x, 2), "raw_y": round(raw_y, 2),
                        "x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2),
                        "conf": round(c, 4), "origin": "detected",
                    }
                    drows.append(row)

            if is_stream:
                need_img = (writer is not None or args.show)
                pending.append((frame.copy() if need_img else None, frame_idx, t, drows))
                delay = max(1, min_frames)
                if len(pending) >= delay:
                    img_f, fi_p, t_p, dets_p = pending.popleft()
                    emit_stream(img_f, fi_p, t_p, dets_p)
            else:
                rows.extend(drows)

            processed += 1
            frame_idx += 1
            if stream_stop or (args.max_frames and processed >= args.max_frames):
                break
            if frame_idx % 200 == 0:
                print(f"  кадр {frame_idx}: найдено колёс {len(drows)}, среднее время инференса {infer_time / processed * 1000:.1f} мс")

        if is_stream:
            while pending and not stream_stop:
                img_f, fi_p, t_p, dets_p = pending.popleft()
                emit_stream(img_f, fi_p, t_p, dets_p)
    finally:
        cap.release()
        if is_stream and writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    n_interp = 0

    if not is_stream:
        base_rows = rows
        base_rows, dropped_rows, dropped_tracks = filter_tracks(
            base_rows, min_frames, args.min_track_conf, args.strong_conf, height,
            args.large_box_frac, args.large_box_conf, args.mid_box_frac, args.mid_box_conf)
        total_dets = len(base_rows)
        detected_frames = len({int(r["frame"]) for r in base_rows})
        tracks_seen = {int(r["wheel_id"]) for r in base_rows if int(r["wheel_id"]) >= 0}
        extra = interpolate_rows(base_rows, max_gap)
        n_interp = len(extra)
        all_rows = sorted(base_rows + extra, key=lambda r: (int(r["frame"]), int(r["wheel_id"])))
        if save_csv:
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                for r in all_rows:
                    w.writerow(r)
        if writer is not None:
            by_frame: dict[int, list[dict]] = defaultdict(list)
            for r in all_rows:
                by_frame[int(r["frame"])].append(r)
            cap2 = cv2.VideoCapture(str(args.source))
            fi = 0
            while True:
                ok, frame = cap2.read()
                if not ok:
                    break
                if args.max_frames and fi >= args.max_frames:
                    break
                drows = by_frame.get(fi, [])
                header = f"det+interp | {Path(args.model).name}"
                img = draw_frame(cv2, frame, drows, fi, fi / fps, header)
                writer.write(img)
                if args.show:
                    cv2.imshow("wheels", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                fi += 1
            cap2.release()
            writer.release()
            print(f"Видео: {video_path}")

    meta = {
        "source": str(args.source),
        "stream": is_stream,
        "model": str(args.model),
        "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "augment": use_tta, "device": device,
        "tracking": use_track, "tracker": args.tracker if use_track else None,
        "keep_untracked": args.keep_untracked,
        "track_filter": {"min_frames": min_frames, "min_conf": args.min_track_conf,
                         "strong_conf": args.strong_conf,
                         "large_box": {"frac": args.large_box_frac, "med_conf": args.large_box_conf},
                         "mid_box": {"frac": args.mid_box_frac, "med_conf": args.mid_box_conf}} if use_track else None,
        "dropped_untracked_boxes": untracked_dropped if use_track else 0,
        "dropped_track_rows": dropped_rows if not is_stream else None,
        "dropped_tracks": dropped_tracks if not is_stream else None,
        "smoothing": smooth,
        "one_euro": {"min_cutoff": args.min_cutoff, "beta": args.beta, "d_cutoff": args.d_cutoff} if smooth else None,
        "max_gap_frames": max_gap,
        "video_fps": fps, "width": width, "height": height,
        "frames_processed": processed,
        "duration_sec": round(processed / fps, 2),
        "detections": total_dets,
        "frames_with_detections": detected_frames,
        "tracked_wheels": len(tracks_seen),
        "interpolated_rows": n_interp,
        "avg_inference_ms": round(infer_time / processed * 1000, 2) if processed else None,
        "processing_fps": round(processed / elapsed, 2) if elapsed > 0 else None,
        "outputs": {
            "video": str(video_path) if writer is not None else None,
            "csv": str(csv_path) if save_csv else None,
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Обработано кадров: {processed} ({processed / fps:.1f} с видео) за {elapsed:.1f} с "
          f"(~{processed / elapsed:.1f} FPS обработки, инференс {infer_time / processed * 1000:.1f} мс/кадр)")
    print(f"Детекций: {total_dets} | кадров с детекциями: {detected_frames}/{processed} | "
          f"треков: {len(tracks_seen)} | интерполировано строк: {n_interp}")
    if use_track:
        extra = f", строк коротких/слабых треков: {dropped_rows}, треков: {dropped_tracks}" if not is_stream else ""
        print(f"Отфильтровано: боксов без трека: {untracked_dropped}{extra}")
    if save_csv:
        print(f"CSV : {csv_path}")
    print(f"Meta: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
