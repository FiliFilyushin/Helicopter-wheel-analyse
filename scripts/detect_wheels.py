"""Детекция и трекинг колёс вертолёта: видеофайл или поток (камера / RTSP).

Что делает:
  1) находит колёса YOLO-моделью (низкий порог conf, чтобы не терять слабые детекции);
  2) присваивает каждому колесу стабильный id (BoT-SORT с компенсацией движения камеры,
     configs/botsort_wheels.yaml) и отбрасывает боксы, не привязанные ни к одному треку
     (это ложные срабатывания на палубе/интерьере);
  3) отбрасывает короткие/слабые треки (фильтр по длине и уверенности: палуба без вертолёта,
     кабина, блики не доживают до min-track-frames кадров или не проходят порог conf;
     крупные bbox — элементы кабины, ящики — требуют более высокой медианной уверенности);
  4) уточняет центр каждого колеса субпиксельно (центроид тёмной области шины внутри bbox —
     момент изображения; при вырожденной маске — центр bbox) и сглаживает траекторию
     (фильтр One-Euro по умолчанию, или фильтр Калмана: --smooth kalman);
  5) для файлов дополнительно интерполирует короткие пропуски (окклюзия, размытие);
  6) печатает прогресс в процентах (сколько осталось, ETA) и в самом начале — какое видео
     обрабатывается и оценку времени; по Ctrl+C (или файлу --stop-file) прерывается аккуратно,
     сохраняя частичные результаты (CSV, meta со status=interrupted, частичное видео);
  7) сохраняет размеченное видео, CSV с координатами центров и meta.json.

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
     raw_x, raw_y — несглаженный центр: субпиксельный центроид тёмной области внутри bbox
                    (--center-mode centroid, по умолчанию) или центр bbox (--center-mode bbox)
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

import numpy as np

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


class Kalman1D:
    """Постоянно-скоростной фильтр Калмана для одной координаты (стандарт real-time).

    Состояние [позиция, скорость]; шум процесса — случайное ускорение (q_a),
    шум измерения — дисперсия центра (r). Математика: predict (F·P·Fᵀ + Q) и
    update (инновация с коэффициентом Калмана K = P·Hᵀ / (H·P·Hᵀ + r)).
    При пропуске дольше 1 с фильтр переинициализируется (камера могла сместиться).
    """

    def __init__(self, r: float = 4.0, q_a: float = 40.0, v0: float = 80.0):
        self.r = float(r)
        self.q_a = float(q_a)
        self.v0 = float(v0)
        self.reset()

    def reset(self) -> None:
        self.x: float | None = None
        self.v = 0.0
        self.p = np.zeros((2, 2))
        self.t: float | None = None

    def __call__(self, z: float, t: float) -> float:
        if self.x is None or self.t is None:
            self.x, self.t = float(z), float(t)
            self.p = np.array([[self.r, 0.0], [0.0, self.v0 ** 2]])
            return float(z)
        dt = float(t) - self.t
        self.t = float(t)
        if dt <= 1e-6:
            dt = 1e-3
        if dt > 1.0:
            self.reset()
            return self.__call__(z, t)
        f = np.array([[1.0, dt], [0.0, 1.0]])
        q = np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0], [dt ** 3 / 2.0, dt ** 2]]) * (self.q_a ** 2)
        # predict
        xp = f @ np.array([self.x, self.v])
        pp = f @ self.p @ f.T + q
        # update
        h = np.array([1.0, 0.0])
        s = float(h @ pp @ h.T) + self.r
        k = pp @ h.T / s
        y = float(z) - float(h @ xp)
        xu = xp + k * y
        pu = (np.eye(2) - np.outer(k, h)) @ pp
        self.x, self.v = float(xu[0]), float(xu[1])
        self.p = pu
        return self.x


def refine_center(cv2, frame_bgr, x1: float, y1: float, x2: float, y2: float):
    """Субпиксельный центр колеса: центроид тёмной области (шина) внутри bbox.

    Математика: Otsu-порог по яркости кропа -> бинарная маска тёмных пикселей ->
    первый момент изображения (центроид): cx = M10/M00, cy = M01/M00.
    Точнее центра bbox: bbox захватывает часть фона/бликов, а шина — самая тёмная
    связная область внутри. Если маска вырождена (однородный кроп, слишком мало или
    слишком много тёмных пикселей) — возвращает None, используется центр bbox.
    Стоимость — доли миллисекунды на детекцию (подходит для real-time).
    """
    xi1, yi1 = max(0, int(round(x1))), max(0, int(round(y1)))
    xi2, yi2 = int(round(x2)), int(round(y2))
    h, w = frame_bgr.shape[:2]
    xi2, yi2 = min(xi2, w), min(yi2, h)
    if xi2 - xi1 < 3 or yi2 - yi1 < 3:
        return None
    crop = frame_bgr[yi1:yi2, xi1:xi2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    area = gray.size
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = thresh == 0
    n = int(dark.sum())
    if n < max(6, area * 0.05) or n > area * 0.92:
        return None
    m = cv2.moments(dark.astype(np.uint8) * 255, binaryImage=True)
    if m["m00"] <= 0:
        return None
    cx = xi1 + m["m10"] / m["m00"]
    cy = yi1 + m["m01"] / m["m00"]
    return min(max(cx, x1), x2), min(max(cy, y1), y2)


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


def _fmt_time(sec: float) -> str:
    """Секунды -> 'м:сс' (например, 125 -> '2:05')."""
    sec = max(0, int(round(float(sec))))
    return f"{sec // 60}:{sec % 60:02d}"


def estimate_ms_per_frame(width: int, height: int, use_tta: bool, use_track: bool = True, imgsz: int = 640) -> float:
    """Грубая оценка времени на кадр (мс): калибровка по GTX 970 (720p ~56 мс, 1080p ~65 мс с TTA, imgsz 640).

    Время инференса YOLO растёт примерно как квадрат imgsz относительно 640 (960 -> ~2.25x).
    """
    mp = (width * height) / 1e6 if (width > 0 and height > 0) else 0.92
    mp = max(0.1, mp)
    per_frame = (49.5 + 7.3 * mp) if use_tta else (24.0 + 5.5 * mp)
    if imgsz and imgsz > 0 and imgsz != 640:
        per_frame *= (float(imgsz) / 640.0) ** 2
    if not use_track:
        per_frame *= 0.85
    return per_frame


def estimate_render_ms_per_frame(width: int, height: int) -> float:
    """Оценка времени записи размеченного видео на кадр (мс) — второй проход."""
    mp = (width * height) / 1e6 if (width > 0 and height > 0) else 0.92
    return 4.0 + 3.0 * max(0.1, mp)


def estimate_total_seconds(frames: int, width: int, height: int, use_tta: bool, save_video: bool,
                           use_track: bool = True, device: str = "0", imgsz: int = 640) -> tuple[float, float, float]:
    """Оценка (всего, этап 1, этап 2) в секундах. device='cpu' — грубый множитель ×10."""
    frames = max(0, int(frames))
    s1 = frames * estimate_ms_per_frame(width, height, use_tta, use_track, imgsz) / 1000.0
    s2 = frames * estimate_render_ms_per_frame(width, height) / 1000.0 if save_video else 0.0
    factor = 10.0 if str(device).strip().lower() == "cpu" else 1.0
    total = (s1 + s2) * factor + 3.0  # + загрузка модели/прогрев
    return total, s1 * factor, s2 * factor


def format_progress(stage: int, stages: int, done: int, total: int | None, elapsed: float,
                    wheels: int | None = None, ms_per_frame: float | None = None,
                    label: str = "", eta: bool = True) -> str:
    """Строка прогресса обработки видео (этап 1 — детекция/трекинг, этап 2 — запись видео).

    Проценты общие: этап 1 занимает 0..90%, этап 2 — 90..100% (запись быстрее детекции).
    В строке: сколько сделано, сколько процентов осталось, сколько прошло и оценка ETA.
    """
    if total and total > 0:
        frac = min(1.0, max(0.0, done / total))
        stage_pct = frac * 100.0
        if stages > 1:
            overall = stage_pct * 0.9 if stage == 1 else 90.0 + stage_pct * 0.1
        else:
            overall = stage_pct
        remaining = max(0.0, 100.0 - overall)
        parts = [f"  [этап {stage}/{stages}] [{overall:3.0f}%] {label}{done}/{total}",
                 f"осталось {remaining:2.0f}%", f"прошло {_fmt_time(elapsed)}"]
        if eta and done > 0:
            parts.append(f"осталось ~{_fmt_time(elapsed / done * (total - done))}")
        if wheels is not None:
            parts.append(f"колёс: {wheels}")
        if ms_per_frame is not None:
            parts.append(f"{ms_per_frame:.1f} мс/кадр")
        return " | ".join(parts)
    parts = [f"  [этап {stage}/{stages}] {label}{done}", f"прошло {_fmt_time(elapsed)}"]
    if wheels is not None:
        parts.append(f"колёс: {wheels}")
    if ms_per_frame is not None:
        parts.append(f"{ms_per_frame:.1f} мс/кадр")
    return " | ".join(parts)


def draw_frame(cv2, frame, drows, frame_idx: int, t: float, header: str, links: bool = True):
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
    if links and len(drows) >= 2:
        # линия, соединяющая центры колёс (устойчивый порядок: слева направо)
        pts = sorted(((int(round(float(r["x"]))), int(round(float(r["y"])))) for r in drows),
                     key=lambda p: (p[0], p[1]))
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], isClosed=False, color=(0, 255, 255), thickness=2)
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
    ap.add_argument("--smooth", choices=["oneeuro", "kalman", "none"], default="oneeuro",
                    help="способ сглаживания центра: oneeuro (по умолчанию), kalman "
                         "(постоянно-скоростной фильтр Калмана — стандарт real-time), none")
    ap.add_argument("--center-mode", choices=["bbox", "centroid"], default="centroid",
                    help="как считать центр колеса: bbox (центр рамки) или centroid "
                         "(субпиксельный центроид тёмной области шины, по умолчанию)")
    ap.add_argument("--no-links", action="store_true",
                    help="не рисовать линии, соединяющие центры колёс, на размеченном видео")
    ap.add_argument("--min-cutoff", type=float, default=1.0, help="One-Euro: сила сглаживания (меньше = глаже)")
    ap.add_argument("--beta", type=float, default=0.05, help="One-Euro: реакция на быстрые движения (больше = отзывчивее)")
    ap.add_argument("--d-cutoff", type=float, default=1.0)
    ap.add_argument("--max-gap", type=int, default=15, help="макс. пропуск (кадров) для интерполяции; 0 = выкл (только файлы)")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--no-video", action="store_true", help="не сохранять размеченное видео")
    ap.add_argument("--no-csv", action="store_true", help="не сохранять CSV")
    ap.add_argument("--show", action="store_true", help="показывать окно (q — выход)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--stop-file", default="",
                    help="файл-флаг для аккурного прерывания: как только он появился, обработка "
                         "останавливается и сохраняет частичные результаты (используется exe-лаунчером)")
    ap.add_argument("--estimate-only", action="store_true",
                    help="только показать параметры видео и оценку времени обработки и выйти (без обработки)")
    return ap.parse_args()


def resolve_model_path(model_arg: str) -> tuple[Path, bool]:
    """Путь к весам: если основной путь не найден (проект скопирован без runs/), берём dist/model/best.pt.

    Возвращает (путь, auto_download) — auto_download=True для коротких имён вроде yolo11n.pt,
    которые Ultralytics скачивает сам.
    """
    model_path = Path(model_arg)
    default_model = str(ROOT / "runs" / "train" / "yolo11n_640" / "weights" / "best.pt")
    if not model_path.exists() and model_arg == default_model:
        fallback = ROOT / "dist" / "model" / "best.pt"
        if fallback.exists():
            model_path = fallback
    auto_download = model_path.name.startswith("yolo") and model_path.suffix == ".pt" and len(model_path.parts) == 1
    return model_path, auto_download


def main() -> int:
    _utf8_stdout()
    args = parse_args()

    import cv2
    import torch

    model_path, auto_download = resolve_model_path(args.model)
    if not model_path.exists() and not auto_download:
        print(f"Модель не найдена: {model_path}")
        print("Обучите модель (scripts/train.py) или укажите --model путь/к/best.pt "
              "(или положите файл в dist/model/best.pt)")
        return 1

    device = args.device
    if device == "":
        device = "0" if torch.cuda.is_available() else "cpu"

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
    total_frames = None
    if not is_stream:
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fc > 0:
            total_frames = fc
        if args.max_frames:
            total_frames = min(total_frames, args.max_frames) if total_frames else args.max_frames

    save_video = (not args.no_video) and ((not is_stream) or args.show)
    if args.no_video:
        save_video = False
    save_csv = not args.no_csv
    use_track = not args.no_track
    smooth_mode = "none" if (args.no_smooth or not use_track) else args.smooth
    smooth = smooth_mode != "none"
    # в потоке интерполяция «задним числом» невозможна
    max_gap = 0 if is_stream else args.max_gap
    # TTA: по умолчанию для файлов (качество важнее скорости), для потока — выключено
    use_tta = (not is_stream) if args.augment is None else bool(args.augment)

    n_est = total_frames or 0
    est_total, est_s1, est_s2 = estimate_total_seconds(n_est, width, height, use_tta, save_video, use_track, device,
                                                        imgsz=args.imgsz)
    if is_stream:
        src_disp = args.source
    else:
        src_disp = str(Path(args.source).resolve()) if Path(args.source).exists() else args.source

    # ---- Заголовок: какое видео обрабатывается + оценка времени (один раз, в самом начале) ----
    print("=" * 72, flush=True)
    if is_stream:
        print(f"Источник : {args.source} (поток / камера)", flush=True)
        if width and height:
            print(f"Кадр     : {width}x{height}, {fps:.2f} fps", flush=True)
    else:
        print(f"Видео    : {src_disp}", flush=True)
        n_txt = f"{total_frames} кадров" if total_frames else "число кадров неизвестно"
        dur_txt = f", {total_frames / fps:.1f} с" if total_frames else ""
        print(f"Параметры: {width}x{height}, {fps:.2f} fps, {n_txt}{dur_txt}", flush=True)
    tracker_name = "BoT-SORT" if use_track else "выкл"
    print(f"Модель   : {model_path.name} | устройство: {device} | TTA: {'вкл' if use_tta else 'выкл'} | "
          f"imgsz: {args.imgsz} | трекер: {tracker_name} | центр: {args.center_mode} | "
          f"сглаж.: {smooth_mode} | линии: {'вкл' if not args.no_links else 'выкл'}", flush=True)
    if not is_stream and n_est:
        stage_note = f"этап 1 (детекция/трекинг) ~{est_s1 / 60:.1f} мин"
        if est_s2 > 0:
            stage_note += f", этап 2 (запись видео) ~{est_s2 / 60:.1f} мин"
        cpu_note = " [CPU: оценка очень грубая]" if str(device).strip().lower() == "cpu" else ""
        print(f"Оценка   : ~{est_total / 60:.1f} мин ({_fmt_time(est_total)}) — {stage_note}{cpu_note}", flush=True)
    print("=" * 72, flush=True)

    if args.estimate_only:
        cap.release()
        return 0

    try:
        from ultralytics import YOLO
        model = YOLO(str(model_path))
    except Exception as e:
        cap.release()
        print(f"Не удалось загрузить модель: {type(e).__name__}: {e}")
        return 1

    stem = "stream" if is_stream else Path(args.source).stem
    out_dir = Path(args.out_dir) if is_stream else Path(args.out_dir) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{stem}_annotated.mp4"
    csv_path = out_dir / f"{stem}_tracks.csv"
    meta_path = out_dir / f"{stem}_meta.json"
    stop_file = Path(args.stop_file) if args.stop_file else None
    if stop_file is not None and stop_file.exists():
        try:
            stop_file.unlink()
        except OSError:
            pass

    def should_stop() -> bool:
        return stop_file is not None and stop_file.exists()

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
    interrupted = False
    untracked_dropped = 0
    dropped_rows = 0
    dropped_tracks = 0
    video_written = None
    video_frames_written = 0
    stream_video_frames = 0

    frame_idx = 0
    processed = 0
    detected_frames = 0
    total_dets = 0
    infer_time = 0.0
    last_progress_frame = -1
    tracks_seen: set[int] = set()
    t_start = time.perf_counter()

    def emit_stream(img_frame, fi: int, ts: float, dets: list[dict]) -> None:
        nonlocal total_dets, detected_frames, stream_stop, stream_video_frames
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
            img = draw_frame(cv2, img_frame, kept, fi, ts, f"det={len(kept)} | {model_path.name}",
                             links=not args.no_links)
            if args.show:
                cv2.imshow("wheels", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stream_stop = True
            if writer is not None:
                writer.write(img)
                stream_video_frames += 1

    print("Старт: этап 1 — детекция и трекинг…", flush=True)
    try:
        while True:
            if should_stop():
                interrupted = True
                print("\n[!] Остановка по запросу: сохраняю частичные результаты…", flush=True)
                break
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
                    if args.center_mode == "centroid":
                        rc = refine_center(cv2, frame, x1, y1, x2, y2)
                        if rc is not None:
                            raw_x, raw_y = rc
                    x, y = raw_x, raw_y
                    if smooth and tid >= 0:
                        prev = last_seen.get(tid)
                        if prev is None or (frame_idx - prev) > int(round(fps)):
                            if smooth_mode == "kalman":
                                filters[tid] = (Kalman1D(), Kalman1D())
                            else:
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
            if frame_idx == 1 or frame_idx % 100 == 0:
                elapsed_now = time.perf_counter() - t_start
                if is_stream:
                    print(f"  [поток] кадр {frame_idx} | прошло {_fmt_time(elapsed_now)} | колёс на кадре: {len(drows)} | "
                          f"{infer_time / processed * 1000:.1f} мс/кадр", flush=True)
                else:
                    stages = 2 if writer is not None else 1
                    last_progress_frame = processed
                    if frame_idx == 1:
                        # первый кадр: ETA ещё врёт (прогрев CUDA), поэтому без неё и без мс/кадр
                        print(format_progress(1, stages, processed, total_frames, elapsed_now, wheels=len(drows),
                                              label="кадр ", eta=False), flush=True)
                    else:
                        print(format_progress(1, stages, processed, total_frames, elapsed_now, wheels=len(drows),
                                              ms_per_frame=infer_time / processed * 1000, label="кадр "), flush=True)
            if stream_stop or (args.max_frames and processed >= args.max_frames):
                break

        if is_stream:
            while pending and not stream_stop and not interrupted:
                if should_stop():
                    interrupted = True
                    print("\n[!] Остановка по запросу: сохраняю частичные результаты…", flush=True)
                    break
                img_f, fi_p, t_p, dets_p = pending.popleft()
                emit_stream(img_f, fi_p, t_p, dets_p)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[!] Прервано (Ctrl+C): сохраняю частичные результаты…", flush=True)
    finally:
        cap.release()
        if is_stream:
            if stream_stop:
                interrupted = True
            if writer is not None:
                writer.release()
                video_written = video_path
                video_frames_written = stream_video_frames
                writer = None
            if csv_file is not None:
                csv_file.close()
                csv_file = None
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    n_interp = 0

    if not is_stream:
        if not interrupted:
            stages_end = 2 if writer is not None else 1
            if processed != last_progress_frame:
                print(format_progress(1, stages_end, processed, total_frames or processed,
                                      time.perf_counter() - t_start,
                                      ms_per_frame=(infer_time / processed * 1000) if processed else None,
                                      label="кадр "), flush=True)
            print("Этап 1 завершён. Этап 2/2: запись размеченного видео…" if writer is not None else "Этап 1 завершён.",
                  flush=True)
        else:
            pct = f" ({processed / total_frames * 100:.0f}%)" if total_frames else ""
            print(f"Обработка остановлена на кадре {processed}{pct}; собираю частичные результаты…", flush=True)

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
            limit = processed
            fi = 0
            t_render = time.perf_counter()
            header = f"det+interp | {model_path.name}"
            try:
                while fi < limit:
                    if not interrupted and should_stop():
                        interrupted = True
                        print("\n[!] Остановка по запросу: сохраняю то, что успело записаться…", flush=True)
                        break
                    ok, frame = cap2.read()
                    if not ok:
                        break
                    drows = by_frame.get(fi, [])
                    img = draw_frame(cv2, frame, drows, fi, fi / fps, header, links=not args.no_links)
                    writer.write(img)
                    video_frames_written = fi + 1
                    if args.show:
                        cv2.imshow("wheels", img)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            interrupted = True
                            break
                    fi += 1
                    if (not interrupted) and fi % 100 == 0 and fi < limit:
                        print(format_progress(2, 2, fi, limit, time.perf_counter() - t_render,
                                              label="запись: кадр "), flush=True)
            except KeyboardInterrupt:
                interrupted = True
                print("\n[!] Запись видео прервана (Ctrl+C): сохраняю то, что успело записаться…", flush=True)
            finally:
                cap2.release()
                writer.release()
                writer = None
            if video_frames_written > 0:
                video_written = video_path
                if not interrupted:
                    print(format_progress(2, 2, video_frames_written, limit, time.perf_counter() - t_render,
                                          label="запись: кадр "), flush=True)
                partial = f" (частично: {video_frames_written} из {limit} кадров)" if video_frames_written < limit else ""
                print(f"Видео: {video_path}{partial}", flush=True)
            else:
                try:
                    if video_path.exists():
                        video_path.unlink()
                except OSError:
                    pass

    progress_percent = None
    if total_frames:
        progress_percent = round(min(100.0, processed / total_frames * 100.0), 1)
    elif not is_stream:
        progress_percent = 100.0

    meta = {
        "source": str(args.source),
        "stream": is_stream,
        "status": "interrupted" if interrupted else "completed",
        "interrupted": interrupted,
        "model": str(model_path),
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
        "smooth_mode": smooth_mode,
        "center_mode": args.center_mode,
        "links": not args.no_links,
        "one_euro": {"min_cutoff": args.min_cutoff, "beta": args.beta, "d_cutoff": args.d_cutoff} if smooth else None,
        "max_gap_frames": max_gap,
        "video_fps": fps, "width": width, "height": height,
        "frames_total": total_frames,
        "frames_processed": processed,
        "progress_percent": progress_percent,
        "estimate_sec": round(est_total, 1) if n_est else None,
        "duration_sec": round(processed / fps, 2),
        "detections": total_dets,
        "frames_with_detections": detected_frames,
        "tracked_wheels": len(tracks_seen),
        "interpolated_rows": n_interp,
        "avg_inference_ms": round(infer_time / processed * 1000, 2) if processed else None,
        "processing_fps": round(processed / elapsed, 2) if elapsed > 0 and processed > 0 else None,
        "video_frames_written": video_frames_written if video_written is not None else 0,
        "outputs": {
            "video": str(video_written) if video_written is not None else None,
            "csv": str(csv_path) if save_csv else None,
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if interrupted:
        pct_txt = f" из {total_frames} ({processed / total_frames * 100:.0f}%)" if total_frames else ""
        print(f"[!] Обработка прервана на кадре {processed}{pct_txt}. Частичные результаты сохранены.", flush=True)
    fps_txt = f"~{processed / elapsed:.1f} FPS обработки, " if elapsed > 0 and processed > 0 else ""
    inf_txt = f"{infer_time / processed * 1000:.1f} мс/кадр" if processed else "—"
    print(f"Обработано кадров: {processed} ({processed / fps:.1f} с видео) за {elapsed:.1f} с ({fps_txt}инференс {inf_txt})")
    print(f"Детекций: {total_dets} | кадров с детекциями: {detected_frames}/{processed} | "
          f"треков: {len(tracks_seen)} | интерполировано строк: {n_interp}")
    if use_track:
        extra_txt = f", строк коротких/слабых треков: {dropped_rows}, треков: {dropped_tracks}" if not is_stream else ""
        print(f"Отфильтровано: боксов без трека: {untracked_dropped}{extra_txt}")
    if save_csv:
        print(f"CSV : {csv_path}")
    print(f"Meta: {meta_path}")

    if stop_file is not None:
        try:
            stop_file.unlink()
        except OSError:
            pass
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
