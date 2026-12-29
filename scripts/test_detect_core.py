"""Тесты логики фильтрации треков в detect_wheels (без GPU и без видео).

Проверяется:
  - track_is_valid: порог длины + медиана/сильный пик conf;
  - TrackQuality: онлайн-подтверждение трека (для потока), буфер его ранних кадров;
  - filter_tracks: офлайн-фильтр выкидывает короткие/слабые треки, не трогая валидные и id<0;
  - interpolate_rows: заполняет только пропуски внутри валидных треков.

Запуск: python scripts/test_detect_core.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_wheels as dw  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def row(frame: int, tid: int, conf: float = 0.8, origin: str = "detected") -> dict:
    return {"frame": frame, "time_sec": round(frame / 30.0, 4), "wheel_id": tid,
            "x": 100.0 + frame, "y": 200.0, "raw_x": 100.0 + frame, "raw_y": 200.0,
            "x1": 95.0, "y1": 190.0, "x2": 105.0, "y2": 210.0,
            "conf": conf if origin == "detected" else "", "origin": origin}


def test_track_is_valid() -> None:
    check(dw.track_is_valid(1, [0.1], 0, 0.45, 0.65), "min_frames=0 — фильтр выключен")
    check(not dw.track_is_valid(7, [0.9] * 7, 8, 0.45, 0.65), "7 кадров < 8 — короткий")
    check(not dw.track_is_valid(8, [0.1] * 8, 8, 0.45, 0.65), "8 кадров, все слабые — слабый")
    check(dw.track_is_valid(8, [0.5] * 8, 8, 0.45, 0.65), "медиана 0.5 >= 0.45 — валидный")
    check(dw.track_is_valid(8, [0.1] * 7 + [0.7], 8, 0.45, 0.65), "сильный пик 0.7 — валидный")
    check(not dw.track_is_valid(8, [0.1] * 7 + [0.6], 8, 0.45, 0.65), "пик 0.6 < 0.65 и медиана низкая — слабый")
    # размер bbox: средние и крупные объекты требуют более высокой медианы
    check(not dw.track_is_valid(20, [0.55] * 19 + [0.75], 12, 0.50, 0.75, side_frac=0.08,
                                large_frac=0.10, large_conf=0.75, mid_frac=0.07, mid_conf=0.60),
          "средний bbox (0.08H) с медианой 0.55 < 0.60 — отбрасывается, пик 0.75 не спасает")
    check(dw.track_is_valid(20, [0.62] * 20, 12, 0.50, 0.75, side_frac=0.08,
                            large_frac=0.10, large_conf=0.75, mid_frac=0.07, mid_conf=0.60),
          "средний bbox с медианой 0.62 — валидный")
    check(not dw.track_is_valid(40, [0.60] * 39 + [1.0], 12, 0.50, 0.75, side_frac=0.20,
                                large_frac=0.10, large_conf=0.75, mid_frac=0.07, mid_conf=0.60),
          "крупный bbox (0.20H) с медианой 0.60 < 0.75 — отбрасывается даже с пиком 1.0")
    check(dw.track_is_valid(40, [0.78] * 40, 12, 0.50, 0.75, side_frac=0.20,
                            large_frac=0.10, large_conf=0.75, mid_frac=0.07, mid_conf=0.60),
          "крупный bbox с медианой 0.78 — валидный")
    check(dw.track_is_valid(20, [0.52] * 20, 12, 0.50, 0.75, side_frac=0.05,
                            large_frac=0.10, large_conf=0.75, mid_frac=0.07, mid_conf=0.60),
          "мелкий bbox (0.05H) проходит по обычному порогу 0.50")


def test_filter_tracks() -> None:
    rows: list[dict] = []
    # трек 1: 10 кадров, уверенный — остаётся
    rows += [row(f, 1, 0.8) for f in range(10)]
    # трек 2: 3 кадра — короткий, убирается
    rows += [row(f, 2, 0.75) for f in range(3)]
    # трек 3: 12 кадров, но слабый (0.3..0.4) — убирается
    rows += [row(f, 3, 0.3 + 0.01 * f) for f in range(12)]
    # трек 4: 9 кадров, один сильный пик — остаётся
    rows += [row(f, 4, 0.7 if f == 4 else 0.2) for f in range(9)]
    # детекция без трека (id=-1) — остаётся (её фильтрует не track_filter, а вызов)
    rows += [row(5, -1, 0.9)]
    kept, dropped_rows, dropped_tracks = dw.filter_tracks(rows, 8, 0.45, 0.65)
    ids = {int(r["wheel_id"]) for r in kept}
    check(ids == {1, 4, -1}, f"оставлены треки {ids}, ожидались {{1, 4, -1}}")
    check(dropped_rows == 3 + 12, f"отброшено строк {dropped_rows}, ожидалось 15")
    check(dropped_tracks == 2, f"отброшено треков {dropped_tracks}, ожидалось 2")
    # выключенный фильтр ничего не меняет
    kept0, d0, t0 = dw.filter_tracks(rows, 0, 0.45, 0.65)
    check(len(kept0) == len(rows) and d0 == 0 and t0 == 0, "min_frames=0 должен отключать фильтр")
    # размер bbox (доля высоты кадра): крупный слабый трек при рамке 720 px отбрасывается
    big = []
    for f in range(20):
        r = row(f, 7, 0.55)
        r.update({"x1": 100.0, "y1": 100.0, "x2": 220.0, "y2": 230.0})  # сторона 130 px = 0.18 H
        big.append(r)
    kept_b, dr_b, dt_b = dw.filter_tracks(big, 12, 0.50, 0.75, frame_h=720.0)
    check(not kept_b and dt_b == 1, "крупный bbox 0.18H с медианой 0.55 должен отбрасываться")
    small = []
    for f in range(20):
        r = row(f, 8, 0.55)
        r.update({"x1": 100.0, "y1": 100.0, "x2": 135.0, "y2": 130.0})  # сторона 35 px = 0.05 H
        small.append(r)
    kept_s, dr_s, dt_s = dw.filter_tracks(small, 12, 0.50, 0.75, frame_h=720.0)
    check(len(kept_s) == 20 and dt_s == 0, "мелкий bbox 0.05H с медианой 0.55 остаётся")


def test_track_quality_online() -> None:
    q = dw.TrackQuality(min_frames=4, min_conf=0.45, strong_conf=0.65)
    for i in range(3):
        q.update(1, 0.8)
        check(not q.confirmed(1), f"после {i + 1} кадров трек ещё не подтверждён")
    q.update(1, 0.8)
    check(q.confirmed(1), "после 4 кадров уверенный трек подтверждён")
    # слабый трек не подтверждается никогда
    for i in range(10):
        q.update(2, 0.2)
        check(not q.confirmed(2), "слабый трек не должен подтверждаться")
    # трек с сильным пиком подтверждается на пороговом кадре
    for i in range(3):
        q.update(3, 0.1)
        check(not q.confirmed(3), "пик ещё не наступил")
    q.update(3, 0.9)
    check(q.confirmed(3), "сильный пик на 4-м кадре подтверждает трек")
    # онлайн-учёт размера bbox: крупный слабоватый трек не подтверждается
    for i in range(10):
        q.update(4, 0.55, side_frac=0.20)
        check(not q.confirmed(4), "крупный bbox (0.20H) с медианой 0.55 не должен подтверждаться")
    for i in range(10):
        q.update(6, 0.55, side_frac=0.05)
        check(not q.confirmed(6) if i < 3 else q.confirmed(6), "мелкий bbox (0.05H) с медианой 0.55 подтверждается")
    # id=-1 и выключенный фильтр — всегда подтверждены
    check(q.confirmed(-1), "id=-1 не фильтруется quality-фильтром")
    q0 = dw.TrackQuality(0, 0.45, 0.65)
    q0.update(5, 0.01)
    check(q0.confirmed(5), "min_frames=0 — всё подтверждено")


def test_interpolate_only_kept_tracks() -> None:
    rows = [row(0, 1, 0.8), row(1, 1, 0.8), row(5, 1, 0.8), row(6, 1, 0.8), row(10, 2, 0.8), row(11, 2, 0.8)]
    kept, _, _ = dw.filter_tracks(rows, 4, 0.45, 0.65)
    extra = dw.interpolate_rows(kept, max_gap=15)
    check(len(extra) == 3 and all(int(r["wheel_id"]) == 1 for r in extra),
          f"интерполироваться должны 3 кадра трека 1, получено {len(extra)}")
    check(sorted(int(r["frame"]) for r in extra) == [2, 3, 4], "кадры интерполяции 2,3,4")


def test_estimate_and_progress() -> None:
    # оценка времени: 1080p с TTA и записью видео — минуты, без видео — меньше
    t_full, s1, s2 = dw.estimate_total_seconds(3828, 1920, 1080, True, True)
    check(200 < t_full < 500, f"оценка 1080p с TTA и видео ожидалась 3-8 мин, получено {t_full:.0f} с")
    check(s2 > 0 and s1 > s2, "этап 1 должен быть длиннее записи видео")
    check(dw.estimate_total_seconds(1000, 1280, 720, True, False)[0] < t_full, "без видео оценка меньше")
    check(dw.estimate_total_seconds(1000, 1280, 720, False, True)[1] <
          dw.estimate_total_seconds(1000, 1280, 720, True, True)[1], "без TTA этап 1 быстрее")
    check(dw.estimate_total_seconds(1000, 1280, 720, True, True, device="cpu")[0] > 5 * t_full / 4,
          "CPU должен давать заметно большую оценку")
    # imgsz: 960 ~ (960/640)^2 = 2.25x к этапу 1 относительно 640, этап записи не меняется
    t640, s1_640, s2_640 = dw.estimate_total_seconds(1000, 1280, 720, True, True, imgsz=640)
    t960, s1_960, s2_960 = dw.estimate_total_seconds(1000, 1280, 720, True, True, imgsz=960)
    check(abs(s1_960 / s1_640 - 2.25) < 1e-6, f"imgsz 960 должен давать x2.25 к этапу 1, получено {s1_960 / s1_640:.3f}")
    check(abs(s2_960 - s2_640) < 1e-9 and t960 > t640, "imgsz не должен влиять на этап записи видео")
    # строка прогресса: процент, остаток, ETA
    line = dw.format_progress(1, 2, 100, 400, 10.0, wheels=2, ms_per_frame=55.0, label="кадр ")
    check("[ 22%]" in line, f"ожидался процент 22 при 100/400 (22.5% от 90), строка: {line}")
    check("осталось 78%" in line, f"ожидался остаток 78%, строка: {line}")
    check("осталось ~0:30" in line, f"ETA должна быть 30 с, строка: {line}")
    check("кадр 100/400" in line and "колёс: 2" in line, f"строка: {line}")
    line2 = dw.format_progress(2, 2, 50, 100, 5.0, label="запись: кадр ")
    check("[ 95%]" in line2 and "осталось  5%" in line2, f"этап 2 должен идти 90..100%, строка: {line2}")
    line3 = dw.format_progress(1, 1, 50, 100, 5.0)
    check("[ 50%]" in line3 and "осталось 50%" in line3, f"без видео 50/100 = 50%, строка: {line3}")
    check(dw._fmt_time(125) == "2:05" and dw._fmt_time(0) == "0:00", "_fmt_time")
    # неизвестное число кадров — без процентов, но со счётчиком
    line4 = dw.format_progress(1, 1, 200, None, 12.0, label="кадр ")
    check("кадр 200" in line4 and "%" not in line4, f"без total процентов быть не должно: {line4}")
    # eta=False (первый кадр после прогрева CUDA) — без прогноза ETA
    line5 = dw.format_progress(1, 2, 1, 150, 1.0, wheels=2, label="кадр ", eta=False)
    check("осталось ~" not in line5 and "осталось 99%" in line5, f"без ETA, но с процентом остатка: {line5}")


def test_launcher_defaults() -> None:
    """Константы по умолчанию в exe-лаунчере (tools/launcher/Launcher.cs) должны совпадать с detect_wheels.py."""
    import re
    launcher = Path(__file__).resolve().parents[1] / "tools" / "launcher" / "Launcher.cs"
    src = launcher.read_text(encoding="utf-8")
    consts = dict(re.findall(r"private\s+const\s+\w+\s+(\w+)\s*=\s*([0-9.]+)\s*;", src))
    old_argv = sys.argv
    sys.argv = ["detect_wheels.py", "--source", "dummy.mp4"]
    try:
        args = dw.parse_args()
    finally:
        sys.argv = old_argv
    pairs = [
        ("DefConf", args.conf), ("DefIou", args.iou), ("DefImgsz", args.imgsz),
        ("DefMinTrackFrames", args.min_track_frames), ("DefMinTrackConf", args.min_track_conf),
        ("DefStrongConf", args.strong_conf), ("DefMaxGap", args.max_gap),
        ("DefMaxFrames", args.max_frames if args.max_frames is not None else 0),
    ]
    for name, py_val in pairs:
        check(name in consts, f"в Launcher.cs нет константы {name}")
        check(abs(float(consts[name]) - float(py_val)) < 1e-9,
              f"Launcher.cs {name}={consts[name]} != detect_wheels.py {py_val}")
    # лаунчер должен уметь передать каждый из этих ключей, и detect_wheels.py должен их знать
    py_src = Path(dw.__file__).read_text(encoding="utf-8")
    for flag in ("--conf", "--iou", "--imgsz", "--min-track-frames", "--min-track-conf", "--strong-conf",
                 "--max-gap", "--max-frames", "--no-augment", "--no-video"):
        check(flag in src, f"Launcher.cs не передаёт {flag}")
        check(flag in py_src, f"detect_wheels.py не знает ключ {flag}")


def test_model_fallback() -> None:
    """Если runs/ нет (проект перенесён), берётся dist/model/best.pt; явный путь не подменяется."""
    import tempfile
    root0 = dw.ROOT
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dw.ROOT = tmp
            default_model = str(tmp / "runs" / "train" / "yolo11n_640" / "weights" / "best.pt")
            fallback = tmp / "dist" / "model" / "best.pt"
            fallback.parent.mkdir(parents=True)
            fallback.write_bytes(b"x")
            p, auto = dw.resolve_model_path(default_model)
            check(p == fallback and not auto, f"без runs/ ожидался fallback dist/model/best.pt, получено {p}")
            explicit = tmp / "custom.pt"
            p2, auto2 = dw.resolve_model_path(str(explicit))
            check(p2 == explicit and not auto2, "явный несуществующий путь не должен подменяться на fallback")
            p3, auto3 = dw.resolve_model_path("yolo11n.pt")
            check(p3 == Path("yolo11n.pt") and auto3, "короткое имя yolo*.pt должно означать auto_download")
    finally:
        dw.ROOT = root0
    check((root0 / "dist" / "model" / "best.pt").exists(), "нет dist/model/best.pt (копия весов для переноса)")
    p, auto = dw.resolve_model_path(str(root0 / "runs" / "train" / "yolo11n_640" / "weights" / "best.pt"))
    check(p.name == "best.pt" and not auto, "основная модель должна находиться")
    # понятное имя модели для шапки/HUD: имя запуска, а не «best.pt»
    check(dw.model_display_name(p) == "yolo11n_640",
          f"ожидалось имя запуска yolo11n_640, получено {dw.model_display_name(p)!r}")
    check(dw.model_display_name(Path("dist/model/best.pt")) == "dist/model/best.pt",
          f"для запасной копии ожидалось dist/model/best.pt, получено {dw.model_display_name(Path('dist/model/best.pt'))!r}")
    check(dw.model_display_name(Path("my_model.pt")) == "my_model.pt", "для произвольного файла — его имя")
    check("links" not in Path(dw.__file__).read_text(encoding="utf-8"), "линия между колёсами должна быть удалена из detect_wheels.py")


def test_kalman_and_centroid() -> None:
    """Калман: на синтетике «постоянная скорость + шум» сглаживает лучше сырых замеров;
    центроид: тёмный диск в сером кропе -> центр диска точнее центра bbox."""
    rng = np.random.default_rng(7)
    t = np.arange(60) / 30.0
    truth = 100.0 + 60.0 * t
    noisy = truth + rng.normal(0, 5.0, t.size)
    kf = dw.Kalman1D(r=4.0, q_a=40.0, v0=80.0)
    out = [kf(z, ti) for z, ti in zip(noisy, t)]
    rmse_raw = float(np.sqrt(np.mean((noisy - truth) ** 2)))
    rmse_k = float(np.sqrt(np.mean((np.array(out) - truth) ** 2)))
    check(rmse_k < rmse_raw * 0.6, f"Калман должен гасить шум (raw={rmse_raw:.2f}, kalman={rmse_k:.2f})")
    # переинициализация при большом пропуске не должна падать
    kf2 = dw.Kalman1D()
    check(abs(kf2(5.0, 0.0) - 5.0) < 1e-9, "первый замер Калмана — как есть")
    check(abs(kf2(300.0, 5.0) - 300.0) < 1e-9, "после пропуска > 1 с — переинициализация")
    # выбор режима: oneeuro / kalman / none задаются ключом
    import re as _re
    src = Path(dw.__file__).read_text(encoding="utf-8")
    check('"--smooth"' in src and 'choices=["oneeuro", "kalman", "none"]' in src, "ключ --smooth объявлен")
    check('"--center-mode"' in src and 'choices=["bbox", "centroid"]' in src, "ключ --center-mode объявлен")

    # центроид: тёмный диск радиусом 8 в центре кропа 40x40, bbox смещён вправо-вниз
    import cv2
    img = np.full((40, 40, 3), 220, dtype=np.uint8)
    cv2.circle(img, (20, 20), 8, (30, 30, 30), -1)
    x1, y1, x2, y2 = 12.0, 12.0, 32.0, 32.0  # bbox-центр (22, 22), истинный центр диска (20, 20)
    rc = dw.refine_center(cv2, img, x1, y1, x2, y2)
    check(rc is not None, "центроид найден")
    check(abs(rc[0] - 20.0) < 0.6 and abs(rc[1] - 20.0) < 0.6,
          f"центроид должен быть у центра диска, получено {rc}")
    # однородный кроп -> None (fallback на bbox-центр)
    plain = np.full((40, 40, 3), 128, dtype=np.uint8)
    check(dw.refine_center(cv2, plain, x1, y1, x2, y2) is None, "однородный кроп -> None")
    # draw_frame не падает с колёсами и без (линии между колёсами удалены)
    drows = [{"origin": "detected", "wheel_id": 1, "x": 10, "y": 10, "x1": 5, "y1": 5, "x2": 15, "y2": 15, "conf": 0.9},
             {"origin": "detected", "wheel_id": 2, "x": 100, "y": 90, "x1": 95, "y1": 85, "x2": 105, "y2": 95, "conf": 0.8}]
    out_img = dw.draw_frame(cv2, img, drows, 0, 0.0, "test")
    check(out_img.shape == img.shape, "draw_frame возвращает кадр")
    out_img2 = dw.draw_frame(cv2, img, [], 0, 0.0, "test")
    check(out_img2.shape == img.shape, "draw_frame без колёс не падает")
    # между центрами колёс в draw_frame ничего не рисуется (нет полилинии): пиксель строго между ними остаётся фоном
    plain2 = np.full((120, 120, 3), 128, dtype=np.uint8)
    dw.draw_frame(cv2, plain2, drows, 0, 0.0, "test")
    check(tuple(int(v) for v in plain2[50, 55]) == (128, 128, 128), "между колёсами не должно быть линии")


def main() -> int:
    tests = [test_track_is_valid, test_filter_tracks, test_track_quality_online,
             test_interpolate_only_kept_tracks, test_estimate_and_progress, test_launcher_defaults,
             test_model_fallback, test_kalman_and_centroid]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"detect_core: все тесты пройдены ({len(tests)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
