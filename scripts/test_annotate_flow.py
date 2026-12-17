"""Headless-проверка сценариев annotate.py (GUI подменяется заглушками cv2).

Проверяется:
  - кадр без боксов не сохраняется (игнорируется);
  - бокс + переход -> сохраняется .txt в формате YOLO;
  - Пробел переходит к следующему неразмеченному и не возвращается к пропущенным в сессии;
  - удаление всех боксов и сохранение -> файл метки удаляется;
  - V / D-на-последнем-кадре -> переход к следующему ролику;
  - A-на-первом-кадре -> переход к предыдущему ролику.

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


def make_frames(frames_dir: Path, n: int = 4, w: int = 320, h: int = 240, prefix: str | None = None):
    import cv2
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imwrite_unicode

    frames_dir.mkdir(parents=True, exist_ok=True)
    prefix = prefix or f"{frames_dir.name}_f"
    for i in range(n):
        img = np.full((h, w, 3), 40 + i * 10, np.uint8)
        cv2.circle(img, (80 + i * 20, 120), 20, (200, 200, 200), -1)
        assert imwrite_unicode(frames_dir / f"{prefix}{i:06d}.jpg", img), "не записался тестовый кадр"


def run_annotate(argv, actions):
    """Запускает annotate.main() с подменённым GUI.

    actions: список действий по одному на «тик» waitKeyEx:
      int -> код клавиши; (int, callable) -> сначала вызвать callable(mouse_cb), затем вернуть код.
    Когда действия кончились — возвращается 'q' (выход).
    """
    import cv2

    state = {"cb": None, "queue": list(actions)}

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


def draw_box(cb, x1=60, y1=100, x2=120, y2=160):
    """Протяжка ЛКМ: down -> move -> up (координаты окна; scale=1.0 при 320x240)."""
    cb(1, x1, y1, 0, None)    # EVENT_LBUTTONDOWN
    cb(0, (x1 + x2) // 2, (y1 + y2) // 2, 0, None)  # EVENT_MOUSEMOVE
    cb(0, x2, y2, 0, None)
    cb(4, x2, y2, 0, None)    # EVENT_LBUTTONUP


def main() -> int:
    _utf8_stdout()
    import cv2  # noqa: F401

    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    frames = SANDBOX / "frames" / "v"
    labels = SANDBOX / "labels"
    make_frames(frames, n=4)

    common = ["--frames-dir", str(SANDBOX / "frames"), "--labels-dir", str(labels)]
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  OK   " if cond else "  FAIL ") + msg)
        ok = ok and cond

    # ============ Сценарий 1: пропуск кадров, сохранение боксов, Пробел ============
    print("Сценарий 1: пропуск / сохранение / Пробел")
    actions = [
        ord("d"),                              # f0: без боксов -> f1 (f0 не сохраняется)
        (ord("d"), lambda cb: draw_box(cb)),   # f1: бокс -> f2 (f1 сохраняется)
        32,                                    # f2: Пробел -> f3 (f2 пропущен)
        (ord("q"), lambda cb: draw_box(cb)),   # f3: бокс -> Q (f3 сохраняется)
    ]
    run_annotate(common + ["--video", "v"], actions)

    l = labels / "v"
    f0, f1, f2, f3 = [l / f"v_f{i:06d}.txt" for i in range(4)]
    check(not f0.exists(), "f0 (без боксов, пролистан) — метки нет")
    check(not f2.exists(), "f2 (без боксов, пропущен Пробелом) — метки нет")
    check(f1.exists() and len(f1.read_text(encoding="utf-8").strip().splitlines()) == 1, "f1 — 1 bbox сохранён")
    check(f3.exists() and len(f3.read_text(encoding="utf-8").strip().splitlines()) == 1,
          "f3 — 1 bbox сохранён (Пробел привёл на f3, а не на пропущенные f0/f2)")

    # ============ Сценарий 2: очистка боксов (X) и уход -> метка удаляется ============
    print("Сценарий 2: удаление всех боксов")
    run_annotate(common + ["--video", "v", "--start", "1"], [ord("x"), ord("d")])
    check(not f1.exists(), "f1 — все боксы удалены (X) -> метка удалена")
    check(f3.exists(), "f3 — метка осталась нетронутой")

    # ============ Сценарий 3: переходы между роликами ============
    print("Сценарий 3: переходы между роликами (v -> v2)")
    sb3 = SANDBOX / "nav"
    if sb3.exists():
        shutil.rmtree(sb3)
    make_frames(sb3 / "frames" / "v", n=3, prefix="v_f")
    make_frames(sb3 / "frames" / "v2", n=2, prefix="v2_f")
    common3 = ["--frames-dir", str(sb3 / "frames"), "--labels-dir", str(sb3 / "labels")]
    L3 = sb3 / "labels"

    def reset_labels():
        shutil.rmtree(L3, ignore_errors=True)

    def write_label(vid, stem, n_boxes=2):
        p = L3 / vid / f"{stem}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(f"0 0.3 0.3 0.1 0.1\n" for _ in range(n_boxes)), encoding="utf-8")

    reset_labels()

    # 3a. V: сразу перейти к следующему ролику (v2) и нарисовать там бокс
    run_annotate(common3 + ["--all"], [ord("v"), (ord("q"), lambda cb: draw_box(cb))])
    v2_lbl = L3 / "v2" / "v2_f000000.txt"
    check(v2_lbl.exists() and len(v2_lbl.read_text(encoding="utf-8").strip().splitlines()) == 1,
          "V -> следующий ролик v2, нарисованный там bbox сохранён в labels/v2")

    # 3b. D на последнем кадре ролика v -> открывается v2
    reset_labels()
    run_annotate(common3 + ["--all", "--start", "2"], [ord("d"), (ord("q"), lambda cb: draw_box(cb))])
    check(v2_lbl.exists() and len(v2_lbl.read_text(encoding="utf-8").strip().splitlines()) == 1,
          "D на последнем кадре ролика v -> переход к следующему ролику v2")

    # 3c. A на первом кадре ролика v2 -> открывается предыдущий ролик v
    reset_labels()
    for i in range(3):
        write_label("v", f"v_f{i:06d}")
    run_annotate(common3 + ["--all"], [ord("a"), ord("x"), (ord("q"), lambda cb: draw_box(cb))])
    # --all стартует на первом неразмеченном = v2_f000000; A -> ролик v, кадр 0; рисуем 1 бокс -> перезапись метки
    v_lbl0 = L3 / "v" / "v_f000000.txt"
    check(v_lbl0.exists() and len(v_lbl0.read_text(encoding="utf-8").strip().splitlines()) == 1,
          "A на первом кадре ролика v2 -> переход к предыдущему ролику v (bbox сохранён в labels/v)")

    # 3d. B -> предыдущий ролик (из v2, открытого на неразмеченном кадре)
    reset_labels()
    for i in range(3):
        write_label("v", f"v_f{i:06d}")
    write_label("v2", "v2_f000000")
    run_annotate(common3 + ["--all"], [ord("b"), ord("x"), (ord("q"), lambda cb: draw_box(cb))])
    check(v_lbl0.exists() and len(v_lbl0.read_text(encoding="utf-8").strip().splitlines()) == 1,
          "B -> переход к предыдущему ролику v")

    # 3e. --all: Пробел доходит до конца ролика v и переходит в v2
    reset_labels()
    run_annotate(common3 + ["--all"], [32, 32, 32, 32, (ord("q"), lambda cb: draw_box(cb))])
    v2_lbls = list((L3 / "v2").glob("*.txt")) if (L3 / "v2").exists() else []
    check(len(v2_lbls) == 1, "--all: Пробел прошёл все кадры v и перешёл в v2")

    shutil.rmtree(SANDBOX, ignore_errors=True)
    print("\nИТОГ:", "annotate flow: все проверки пройдены" if ok else "annotate flow: ЕСТЬ ОШИБКИ")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
