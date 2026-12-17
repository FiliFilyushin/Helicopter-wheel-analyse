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


def main() -> int:
    tests = [test_track_is_valid, test_filter_tracks, test_track_quality_online, test_interpolate_only_kept_tracks]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"detect_core: все тесты пройдены ({len(tests)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
