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

    # ---- вид окна: вписать / зум / панорама ----
    # «вписать»: мелкие кадры растягиваются, большие — уменьшаются
    VW, VH, s0 = ac.fit_size(320, 240, 1280, 760)
    assert (VW, VH) == (1013, 760) and approx((s0,), (760 / 240,), 1e-9), (VW, VH, s0)
    VW, VH, s0 = ac.fit_size(1920, 1080, 1280, 760)
    assert (VW, VH) == (1280, 720) and approx((s0,), (1280 / 1920,), 1e-9), (VW, VH, s0)

    # zoom=1: виден весь кадр целиком
    W2, H2 = 1920, 1080
    g = ac.view_geom(W2, H2, 1.0, None, 1280, 760)
    assert (g["ix0"], g["iy0"], g["cw"], g["ch"]) == (0, 0, W2, H2), g
    assert approx((g["sx"], g["sy"]), (1280 / W2, 720 / H2), 1e-9)
    assert approx(ac.screen_to_image(g, 0, 0), (0, 0)) and approx(ac.screen_to_image(g, 1280, 720), (W2, H2))

    # зум колесом вокруг курсора: точка под курсором остаётся на месте
    for anchor in ((640, 360), (300, 200), (1100, 650)):
        g0 = ac.view_geom(W2, H2, 1.0, None, 1280, 760)
        p_before = ac.screen_to_image(g0, *anchor)
        z, c = ac.zoom_view(W2, H2, 1.0, None, 4.0, anchor, 1280, 760)
        g1 = ac.view_geom(W2, H2, z, c, 1280, 760)
        p_after = ac.screen_to_image(g1, *anchor)
        assert z == 4.0
        assert abs(p_after[0] - p_before[0]) <= 1.0 and abs(p_after[1] - p_before[1]) <= 1.0, (anchor, p_before, p_after)
        # масштаб зума в 4 раза больше «вписать»
        assert approx((g1["sx"],), (g0["sx"] * 4,), 0.02), (g1["sx"], g0["sx"])
        # окно не выходит за кадр
        assert 0 <= g1["ix0"] and g1["ix0"] + g1["cw"] <= W2 and 0 <= g1["iy0"] and g1["iy0"] + g1["ch"] <= H2

    # зум к центру без якоря: центр вида не меняется
    z, c = ac.zoom_view(W2, H2, 1.0, None, 2.0, None, 1280, 760)
    assert z == 2.0 and approx(c, (W2 / 2, H2 / 2))

    # предел приближения: не больше MAX_SCREEN_SCALE экранных px на px кадра
    z, c = ac.zoom_view(W2, H2, 1.0, None, 1000.0, (640, 360), 1280, 760)
    g = ac.view_geom(W2, H2, z, c, 1280, 760)
    assert z == ac.max_zoom(W2, H2, 1280, 760) and approx((g["sx"],), (ac.MAX_SCREEN_SCALE,), 0.05), (z, g["sx"])
    # уменьшение ниже 1 -> сброс к «вписать»
    z, c = ac.zoom_view(W2, H2, 4.0, (500, 400), 0.01, None, 1280, 760)
    assert z == 1.0 and approx(c, (W2 / 2, H2 / 2)), (z, c)

    # ограничение центра: окно не уезжает за край кадра
    cx, cy = ac.clamp_view_center(W2, H2, 4.0, -500, -500)
    assert approx((cx, cy), (W2 / 8, H2 / 8)), (cx, cy)
    cx, cy = ac.clamp_view_center(W2, H2, 4.0, 99999, 99999)
    assert approx((cx, cy), (W2 - W2 / 8, H2 - H2 / 8)), (cx, cy)
    assert approx(ac.clamp_view_center(W2, H2, 1.0, 10, 20), (W2 / 2, H2 / 2))  # при zoom=1 центр зафиксирован

    # панорама: при zoom=4 кадр едет за курсором; при zoom=1 ничего не двигается
    g = ac.view_geom(W2, H2, 4.0, (W2 / 2, H2 / 2), 1280, 760)
    nc = ac.pan_view(W2, H2, 4.0, (W2 / 2, H2 / 2), 100.0, 50.0, 1280, 760)
    assert approx(nc, (W2 / 2 - 100.0 / g["sx"], H2 / 2 - 50.0 / g["sy"]), 1e-6), (nc, g["sx"])
    nc = ac.pan_view(W2, H2, 1.0, None, 100.0, 50.0, 1280, 760)
    assert approx(nc, (W2 / 2, H2 / 2))

    print("annot_core: все тесты пройдены")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
