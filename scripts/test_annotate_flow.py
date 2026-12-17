"""Headless-проверка сценариев annotate.py (GUI подменяется заглушками cv2).

Проверяется:
  - кадр без боксов не сохраняется (игнорируется);
  - бокс + переход -> сохраняется .txt в формате YOLO;
  - Пробел переходит к следующему неразмеченному и не возвращается к пропущенным в сессии;
  - удаление всех боксов и сохранение -> файл метки удаляется.

Запуск: .venv\\Scripts\\python.exe scripts\\test_annotate_flow.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SANDBOX = ROOT / "sandbox" / "annot_flow"


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def make_frames(frames_dir: Path, n: int = 4, w: int = 320, h: int = 240):
    import cv2
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imwrite_unicode

    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.full((h, w, 3), 40 + i * 10, np.uint8)
        cv2.circle(img, (80 + i * 20, 120), 20, (200, 200, 200), -1)
        assert imwrite_unicode(frames_dir / f"v_f{i:06d}.jpg", img), "не записался тестовый кадр"


def run_annotate(argv, actions):
    """Запускает annotate.main() с подменённым GUI.

    actions: список действий по одному на «тик» waitKeyEx:
      int -> код клавиши; (int, callable) -> сначала вызвать callable(mouse_cb), затем вернуть код.
    """
    import cv2

    state = {"cb": None, "queue": list(actions), "done": False}

    orig = {k: getattr(cv2, k) for k in ("namedWindow", "setMouseCallback", "imshow", "waitKeyEx",
                                         "destroyAllWindows")}

    def fake_waitkey(*_a, **_k):
        if not state["queue"]:
            return ord("q")
        act = state["queue"].pop(0)
        if isinstance(act, tuple):
            key, fn = act
            if fn is not None:
                fn(state["cb"])
            return key
        return act

    cv2.namedWindow = lambda *a, **k: None
    cv2.setMouseCallback = lambda win, cb, *a, **k: state.__setitem__("cb", cb)
    cv2.imshow = lambda *a, **k: None
    cv2.waitKeyEx = fake_waitkey
    cv2.destroyAllWindows = lambda *a, **k: None

    import importlib
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import annotate
    importlib.reload(annotate)
    old_argv = sys.argv
    sys.argv = ["annotate.py"] + argv
    try:
        annotate.main()
    finally:
        sys.argv = old_argv
        for k, v in orig.items():
            setattr(cv2, k, v)
        print()  # разделитель


def draw_box(cb, x1=60, y1=100, x2=120, y2=160):
    """Протяжка ЛКМ: down -> move -> up (координаты окна; scale=1.0 при 320x240)."""
    cb(1, x1, y1, 0, None)    # EVENT_LBUTTONDOWN
    cb(0, (x1 + x2) // 2, (y1 + y2) // 2, 0, None)  # EVENT_MOUSEMOVE
    cb(0, x2, y2, 0, None)
    cb(4, x2, y2, 0, None)    # EVENT_LBUTTONUP


def main() -> int:
    _utf8_stdout()
    import cv2

    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    frames = SANDBOX / "frames" / "v"
    labels = SANDBOX / "labels"
    make_frames(frames)

    common = ["--frames-dir", str(SANDBOX / "frames"), "--labels-dir", str(labels)]

    # --- Сценарий 1: f0 пропущен (D), f1 нарисован и сохранён, f2 пропущен (Пробел), f3 нарисован и сохранён (Q)
    actions = [
        ord("d"),                       # на f0: ничего не рисуем, уходим -> f1
        (ord("d"), lambda cb: draw_box(cb)),  # на f1: рисуем бокс и уходим -> сохраняется f1
        32,                             # на f2: Пробел -> пропускаем f2, идём к f3 (не к f0/f1/f2)
        (ord("q"), lambda cb: draw_box(cb)),  # на f3: рисуем и выходим -> сохраняется f3
    ]
    run_annotate(common + ["--video", "v"], actions)

    l = labels / "v"
    f0, f1, f2, f3 = [l / f"v_f{i:06d}.txt" for i in range(4)]
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  OK   " if cond else "  FAIL ") + msg)
        ok = ok and cond

    check(not f0.exists(), "f0 (без боксов, пролистан) — метки нет")
    check(not f2.exists(), "f2 (без боксов, пропущен Пробелом) — метки нет")
    check(f1.exists() and len(f1.read_text(encoding="utf-8").strip().splitlines()) == 1, "f1 — 1 bbox сохранён")
    check(f3.exists() and len(f3.read_text(encoding="utf-8").strip().splitlines()) == 1,
          "f3 — 1 bbox сохранён (Пробел привёл именно на f3, а не на пропущенные f0/f2)")

    # --- Сценарий 2: на размеченном f1 чистим боксы (X) и уходим (D) -> метка удаляется, кадр игнорируется
    run_annotate(common + ["--video", "v", "--start", "1"], [ord("x"), ord("d")])
    check(not f1.exists(), "f1 — все боксы удалены (X) -> метка удалена")
    check(f3.exists(), "f3 — метка осталась нетронутой")

    shutil.rmtree(SANDBOX, ignore_errors=True)
    print("\nИТОГ:", "annotate flow: все проверки пройдены" if ok else "annotate flow: ЕСТЬ ОШИБКИ")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
