"""Юникод-безопасное чтение/запись изображений (cv2.imread/imwrite не работают с кириллицей в пути на Windows)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    p = Path(path)
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, img, params=None) -> bool:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    try:
        buf.tofile(str(p))
    except OSError:
        return False
    return True
