"""Юнит-тесты чистой логики разметки (scripts/annot_core.py).

Запуск: .venv\\Scripts\\python.exe scripts\\test_annot_core.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annot_core as ac  # noqa: E402


def approx(a, b, eps=1e-6):
    return all(abs(x - y) <= eps for x, y in zip(a, b))


def main() -> int:
    W, H = 1280, 720
    # hit-test: уголок и inside
    boxes = [[100, 100, 200, 180], [300, 300, 400, 400]]
    assert ac.hit_test(boxes, 103, 178, 6) == (0, "bl")
    assert ac.hit_test(boxes, 150, 140, 6) == (0, "inside")
    assert ac.hit_test(boxes, 400, 400, 6) == (1, "br")
    assert ac.hit_test(boxes, 50, 50, 6) == (None, None)
    # приоритет верхнего (последнего) бокса
    boxes2 = [[100, 100, 200, 200], [150, 150, 250, 250]]
    assert ac.hit_test(boxes2, 180, 180, 6) == (1, "inside")
    # движение с ограничением рамками кадра
    b = ac.move_box([10, 10, 110, 60], -50, -50, W, H)
    assert approx(b, [0, 0, 100, 50]), b
    b = ac.move_box([100, 100, 200, 160], 5000, 5000, W, H)
    assert approx(b, [1180, 660, 1280, 720]), b
    # ресайз за уголок
    b = ac.resize_box([100, 100, 200, 200], "br", 260, 240, W, H)
    assert approx(b, [100, 100, 260, 240]), b
    b = ac.resize_box([100, 100, 200, 200], "tl", 60, 50, W, H)
    assert approx(b, [60, 50, 200, 200]), b
    # ресайз «наизнанку» — не ломается
    b = ac.resize_box([100, 100, 200, 200], "tl", 250, 260, W, H)
    assert approx(b, [200, 200, 250, 260]), b  # перетащили за противоположный угол — bbox перевернулся
    # нормализация туда-обратно
    src = [[100, 50, 300, 250], [0, 0, 1280, 720]]
    lines = ac.boxes_to_norm(src, W, H)
    back = ac.norm_to_boxes(lines, W, H)
    for a, c in zip(src, back):
        assert approx(a, c, 1e-2), (a, c)
    # центр
    assert ac.center_of([100, 100, 200, 200]) == (150.0, 150.0)
    print("annot_core: все тесты пройдены")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
