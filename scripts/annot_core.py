"""Чистая логика разметки bbox (без GUI): hit-test, перемещение, ресайз, нормализация,
а также геометрия вида окна (вписать/зум/панорама).

Используется scripts/annotate.py; тестируется отдельно (scripts/test_annot_core.py).
Все bbox в пикселях исходного кадра: [x1, y1, x2, y2] (float).
"""
from __future__ import annotations

HANDLE_HALF = 6  # полуразмер зоны захвата уголка (px исходного кадра, с учётом zoom)


def clamp_box(b, W, H, min_size=4.0):
    x1, y1, x2, y2 = b
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = max(0.0, min(float(W), x1))
    x2 = max(0.0, min(float(W), x2))
    y1 = max(0.0, min(float(H), y1))
    y2 = max(0.0, min(float(H), y2))
    if x2 - x1 < min_size:
        if x1 + min_size <= W:
            x2 = x1 + min_size
        else:
            x1 = max(0.0, x2 - min_size)
    if y2 - y1 < min_size:
        if y1 + min_size <= H:
            y2 = y1 + min_size
        else:
            y1 = max(0.0, y2 - min_size)
    return [x1, y1, x2, y2]


def hit_test(boxes, x, y, tol=6.0, prefer_handle=True):
    """Что под курсором: ('<idx>', part) или (None, None). part: 'br','bl','tr','tl','inside'.

    Проверяем с конца (верхние боксы приоритетнее). Уголки важнее 'inside'.
    """
    # 1) уголки (по всем боксам, сверху вниз)
    if prefer_handle:
        for i in range(len(boxes) - 1, -1, -1):
            x1, y1, x2, y2 = boxes[i]
            for part, (px, py) in (("br", (x2, y2)), ("bl", (x1, y2)), ("tr", (x2, y1)), ("tl", (x1, y1))):
                if abs(x - px) <= tol and abs(y - py) <= tol:
                    return i, part
    # 2) inside (сверху вниз)
    for i in range(len(boxes) - 1, -1, -1):
        x1, y1, x2, y2 = boxes[i]
        if x1 <= x <= x2 and y1 <= y <= y2:
            return i, "inside"
    return None, None


def move_box(box, dx, dy, W, H, min_size=4.0):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    nx1 = min(max(0.0, x1 + dx), W - w)
    ny1 = min(max(0.0, y1 + dy), H - h)
    return clamp_box([nx1, ny1, nx1 + w, ny1 + h], W, H, min_size)


def resize_box(box, part, x, y, W, H, min_size=4.0):
    x1, y1, x2, y2 = box
    if part == "br":
        x2, y2 = x, y
    elif part == "bl":
        x1, y2 = x, y
    elif part == "tr":
        x2, y1 = x, y
    elif part == "tl":
        x1, y1 = x, y
    return clamp_box([x1, y1, x2, y2], W, H, min_size)


def boxes_to_norm(boxes, W, H):
    """[[x1,y1,x2,y2], ...] (px) -> строки YOLO '0 cx cy w h' (норм.)."""
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx = (x1 + x2) / 2.0 / W
        cy = (y1 + y2) / 2.0 / H
        bw = (x2 - x1) / W
        bh = (y2 - y1) / H
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def norm_to_boxes(lines, W, H):
    """Строки YOLO '0 cx cy w h' -> [[x1,y1,x2,y2], ...] в пикселях."""
    boxes = []
    for line in lines:
        p = line.split()
        if len(p) != 5:
            continue
        try:
            cx, cy, bw, bh = (float(v) for v in p[1:])
        except ValueError:
            continue
        boxes.append([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H])
    return boxes


def center_of(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


# ---------------------------------------------------------------------------
# Вид окна: «вписать в окно» (с растягиванием мелких кадров), зум, панорама.
#
# Вид задаётся парой (zoom, center): zoom — множитель к масштабу «вписать» (>= 1),
# center — точка кадра (в пикселях), которая находится в центре окна.
# В окне показывается прямоугольник кадра img[iy0:iy0+ch, ix0:ix0+cw], растянутый до VW×VH.
# Соответствие координат: xw = (x - ix0) * sx,  yw = (y - iy0) * sy.
# ---------------------------------------------------------------------------

MAX_SCREEN_SCALE = 6.0  # максимум экранных пикселей на пиксель кадра (предел приближения)


def fit_size(w, h, win_w, win_h):
    """Размер окна под кадр w×h: кадр вписывается в win_w×win_h, мелкие кадры растягиваются.

    Возвращает (VW, VH, base_scale), где base_scale — экранных пикселей на пиксель кадра
    в режиме «вписать».
    """
    s0 = min(win_w / float(w), win_h / float(h))
    return max(1, int(round(w * s0))), max(1, int(round(h * s0))), s0


def max_zoom(w, h, win_w, win_h, max_screen_scale=MAX_SCREEN_SCALE):
    """Предельный zoom (множитель к «вписать»), при котором масштаб <= max_screen_scale."""
    _, _, s0 = fit_size(w, h, win_w, win_h)
    return max(1.0, max_screen_scale / s0)


def clamp_view_center(w, h, zoom, cx, cy):
    """Ограничивает центр вида так, чтобы окно не выходило за пределы кадра."""
    z = max(1.0, float(zoom))
    if z <= 1.0:
        return w / 2.0, h / 2.0
    hw, hh = w / (2.0 * z), h / (2.0 * z)
    cx = min(max(float(cx), hw), w - hw)
    cy = min(max(float(cy), hh), h - hh)
    return cx, cy


def view_geom(w, h, zoom, center, win_w, win_h, max_screen_scale=MAX_SCREEN_SCALE):
    """Геометрия видимой области (см. комментарий выше).

    Возвращает dict: ix0, iy0, cw, ch (вырез из кадра), sx, sy (экранных px на px кадра),
    VW, VH (размер окна), zoom и center (уже с учётом ограничений).
    """
    VW, VH, s0 = fit_size(w, h, win_w, win_h)
    z = max(1.0, min(float(zoom), max(1.0, max_screen_scale / s0)))
    cx, cy = center if center is not None else (w / 2.0, h / 2.0)
    cx, cy = clamp_view_center(w, h, z, cx, cy)
    vis_w, vis_h = w / z, h / z
    x0 = min(max(0.0, cx - vis_w / 2.0), w - vis_w)
    y0 = min(max(0.0, cy - vis_h / 2.0), h - vis_h)
    cw = min(w, max(1, int(round(vis_w))))
    ch = min(h, max(1, int(round(vis_h))))
    ix0 = min(max(0, int(round(x0))), w - cw)
    iy0 = min(max(0, int(round(y0))), h - ch)
    return {"ix0": ix0, "iy0": iy0, "cw": cw, "ch": ch,
            "sx": VW / cw, "sy": VH / ch, "VW": VW, "VH": VH, "zoom": z, "center": (cx, cy)}


def screen_to_image(geom, xw, yw):
    """Экранные координаты окна -> координаты кадра."""
    return geom["ix0"] + xw / geom["sx"], geom["iy0"] + yw / geom["sy"]


def image_to_screen(geom, x, y):
    """Координаты кадра -> экранные координаты окна."""
    return (x - geom["ix0"]) * geom["sx"], (y - geom["iy0"]) * geom["sy"]


def zoom_view(w, h, zoom, center, factor, anchor, win_w, win_h, max_screen_scale=MAX_SCREEN_SCALE):
    """Изменить зум в factor раз; точка кадра под `anchor` (экранные x, y) остаётся на месте.

    anchor=None — зум к центру окна. Возвращает (new_zoom, (new_cx, new_cy)).
    """
    g = view_geom(w, h, zoom, center, win_w, win_h, max_screen_scale)
    zmax = max_zoom(w, h, win_w, win_h, max_screen_scale)
    z = max(1.0, min(g["zoom"] * float(factor), zmax))
    cx, cy = g["center"]
    if anchor is not None and z > 1.0:
        ax, ay = anchor
        px, py = screen_to_image(g, ax, ay)       # точка кадра под якорем (при старом виде)
        s = g["sx"] * (z / g["zoom"])             # новый масштаб
        ncx = px - (ax - g["VW"] / 2.0) / s
        ncy = py - (ay - g["VH"] / 2.0) / s
        ncx, ncy = clamp_view_center(w, h, z, ncx, ncy)
    else:
        ncx, ncy = cx, cy
    if z <= 1.0:
        ncx, ncy = w / 2.0, h / 2.0
    return z, (ncx, ncy)


def pan_view(w, h, zoom, center, dx_screen, dy_screen, win_w, win_h, max_screen_scale=MAX_SCREEN_SCALE):
    """Панорамирование: сдвиг изображения за курсором на (dx_screen, dy_screen) экранных px."""
    g = view_geom(w, h, zoom, center, win_w, win_h, max_screen_scale)
    cx, cy = g["center"]
    ncx = cx - dx_screen / g["sx"]
    ncy = cy - dy_screen / g["sy"]
    return clamp_view_center(w, h, g["zoom"], ncx, ncy)
