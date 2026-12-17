"""Чистая логика разметки bbox (без GUI): hit-test, перемещение, ресайз, нормализация.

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
