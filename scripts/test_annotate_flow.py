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


def mouse_action(cb, event, x, y, flags=0):
    """Одно событие мыши (например, колесо или правая кнопка) — без нажатия клавиши."""
    return (-1, lambda cb_: cb_(event, x, y, flags, None))


def parse_norm_first(path: Path):
    """Первая строка метки YOLO -> (cx, cy, w, h)."""
    line = path.read_text(encoding="utf-8").strip().splitlines()[0]
    vals = [float(v) for v in line.split()[1:]]
    return vals[0], vals[1], vals[2], vals[3]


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

    # ============ Сценарий 4: зум колесом, точность координат, сброс, панорама ============
    print("Сценарий 4: зум / панорама / точность координат")
    import annot_core as ac
    import cv2 as _cv2

    sb4 = SANDBOX / "zoom"
    if sb4.exists():
        shutil.rmtree(sb4)
    W4, H4 = 320, 240
    make_frames(sb4 / "frames" / "z", n=3, prefix="z_f", w=W4, h=H4)
    common4 = ["--frames-dir", str(sb4 / "frames"), "--labels-dir", str(sb4 / "labels")]
    L4 = sb4 / "labels" / "z"
    WIN_W, WIN_H = 1280, 760
    M_WHEEL = int(_cv2.EVENT_MOUSEWHEEL)
    M_RDOWN = int(_cv2.EVENT_RBUTTONDOWN)
    M_RUP = int(_cv2.EVENT_RBUTTONUP)

    def wheel_up(xw, yw, n=1, up=True):
        return [mouse_action(None, M_WHEEL, xw, yw, (120 if up else -120) << 16) for _ in range(n)]

    def expect_norm(g, xw, yw):
        px, py = ac.screen_to_image(g, xw, yw)
        return px / W4, py / H4

    def save_label():
        shutil.rmtree(sb4 / "labels", ignore_errors=True)

    VW0, VH0, _ = ac.fit_size(W4, H4, WIN_W, WIN_H)

    # 4a. zoom=1: мелкий кадр 320x240 растянут до окна; bbox в экранных координатах ложится точно
    save_label()
    run_annotate(common4 + ["--video", "z"], [(ord("q"), lambda cb: draw_box(cb, 100, 100, 300, 400))])
    lbl = L4 / "z_f000000.txt"
    cx, cy, bw, bh = parse_norm_first(lbl)
    check(abs(cx - 200 / VW0) < 1e-3 and abs(cy - 250 / VH0) < 1e-3,
          f"zoom=1 (вписать): центр bbox в метке совпадает с экранным ({cx:.4f}, {cy:.4f}) vs ({200 / VW0:.4f}, {250 / VH0:.4f})")

    # 4b. зум колесом вокруг курсора: 2 щелчка по (500, 300); bbox рисуем в увеличенном виде
    save_label()
    z, c = 1.0, None
    for _ in range(2):
        z, c = ac.zoom_view(W4, H4, z, c, 1.25, (500, 300), WIN_W, WIN_H)
    g = ac.view_geom(W4, H4, z, c, WIN_W, WIN_H)
    exp_cx, exp_cy = expect_norm(g, 500, 400)  # центр бокса (400,300)-(600,500) на экране
    run_annotate(common4 + ["--video", "z"], wheel_up(500, 300, 2) + [(ord("q"), lambda cb: draw_box(cb, 400, 300, 600, 500))])
    cx, cy, bw, bh = parse_norm_first(lbl)
    check(g["zoom"] > 1.0 and abs(cx - exp_cx) < 1e-3 and abs(cy - exp_cy) < 1e-3,
          f"зум x{z:.2f} колесом: bbox в увеличенном кадре лёг в правильные координаты ({cx:.4f}, {cy:.4f}) vs ({exp_cx:.4f}, {exp_cy:.4f})")
    # размер бокса в кадре 200/sx x 200/sy px (здесь sx ~ 1.56 * s0)
    exp_bw, exp_bh = 200 / g["sx"] / W4, 200 / g["sy"] / H4
    check(abs(bw - exp_bw) < 2e-3 and abs(bh - exp_bh) < 2e-3, f"размер bbox в зумленном виде: ({bw:.4f}, {bh:.4f}) vs ({exp_bw:.4f}, {exp_bh:.4f})")

    # 4c. клавиша 0 сбрасывает зум к «вписать»
    save_label()
    run_annotate(common4 + ["--video", "z"],
                 wheel_up(500, 300, 2) + [ord("0"), (ord("q"), lambda cb: draw_box(cb, 100, 100, 300, 400))])
    cx, cy, bw, bh = parse_norm_first(lbl)
    check(abs(cx - 200 / VW0) < 1e-3 and abs(cy - 250 / VH0) < 1e-3, "клавиша 0 сбросила зум к «вписать»")

    # 4d. уменьшение ниже 1 не ломает вид (колёсико «от себя»)
    save_label()
    run_annotate(common4 + ["--video", "z"],
                 wheel_up(640, 380, 3, up=False) + [(ord("q"), lambda cb: draw_box(cb, 100, 100, 300, 400))])
    cx, cy, bw, bh = parse_norm_first(lbl)
    check(abs(cx - 200 / VW0) < 1e-3 and abs(cy - 250 / VH0) < 1e-3, "колесо «от себя» при zoom=1 оставляет кадр в «вписать»")

    # 4e. панорама правой кнопкой (после зума x1.56): кадр сдвигается, bbox ложится точно
    save_label()
    z, c = 1.0, None
    for _ in range(2):
        z, c = ac.zoom_view(W4, H4, z, c, 1.25, (640, 380), WIN_W, WIN_H)
    nc = ac.pan_view(W4, H4, z, c, -100.0, -50.0, WIN_W, WIN_H)
    g = ac.view_geom(W4, H4, z, nc, WIN_W, WIN_H)
    exp_cx, exp_cy = expect_norm(g, 500, 400)
    pan_actions = wheel_up(640, 380, 2) + [
        mouse_action(None, M_RDOWN, 600, 400),
        mouse_action(None, _cv2.EVENT_MOUSEMOVE, 500, 350),
        mouse_action(None, M_RUP, 500, 350),
        (ord("q"), lambda cb: draw_box(cb, 400, 300, 600, 500)),
    ]
    run_annotate(common4 + ["--video", "z"], pan_actions)
    cx, cy, bw, bh = parse_norm_first(lbl)
    check(abs(cx - exp_cx) < 1e-3 and abs(cy - exp_cy) < 1e-3,
          f"панорама RMB: bbox лёг в правильные координаты ({cx:.4f}, {cy:.4f}) vs ({exp_cx:.4f}, {exp_cy:.4f})")

    # 4f. при переходе на следующий кадр зум сбрасывается
    save_label()
    run_annotate(common4 + ["--video", "z"],
                 wheel_up(500, 300, 2) + [ord("d"), (ord("q"), lambda cb: draw_box(cb, 100, 100, 300, 400))])
    lbl1 = L4 / "z_f000001.txt"
    cx, cy, bw, bh = parse_norm_first(lbl1)
    check(lbl1.exists() and abs(cx - 200 / VW0) < 1e-3 and abs(cy - 250 / VH0) < 1e-3,
          "после D (следующий кадр) зум сброшен к «вписать»")

    # ============ Сценарий 5: черновики модели (draft_labels) ============
    print("Сценарий 5: черновики модели")
    sb5 = SANDBOX / "drafts"
    if sb5.exists():
        shutil.rmtree(sb5)
    make_frames(sb5 / "frames" / "z", n=4, prefix="z_f", w=W4, h=H4)
    L5 = sb5 / "labels"
    D5 = sb5 / "drafts"
    common5 = ["--frames-dir", str(sb5 / "frames"), "--labels-dir", str(L5), "--draft-dir", str(D5)]

    def write_draft(stem, n_boxes=2, line="0 0.3 0.3 0.1 0.1"):
        p = D5 / "z" / f"{stem}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(f"{line}\n" for _ in range(n_boxes)), encoding="utf-8")
        return p

    # 5a. черновик на f0 -> D без правок -> черновик принят как финальная метка, файл черновика удалён
    d0 = write_draft("z_f000000", n_boxes=2)
    run_annotate(common5 + ["--video", "z"], [ord("d")])
    f0l = L5 / "z" / "z_f000000.txt"
    check(f0l.exists() and len(f0l.read_text(encoding="utf-8").strip().splitlines()) == 2,
          "черновик f0: D без правок -> сохранён в labels (2 bbox)")
    check(not d0.exists(), "черновик f0 удалён после принятия")

    # 5b. черновик на f1 -> X (очистить) -> D -> метки нет, черновик удалён (кадр игнорируется)
    d1 = write_draft("z_f000001", n_boxes=1)
    run_annotate(common5 + ["--video", "z", "--start", "1"], [ord("x"), ord("d")])
    check(not (L5 / "z" / "z_f000001.txt").exists(), "черновик f1: X + D -> метки нет (кадр игнорируется)")
    check(not d1.exists(), "черновик f1 удалён после отклонения")

    # 5c. черновик на f2 -> сразу Q -> ничего не сохранено, черновик на месте (кадр не подтверждён)
    d2 = write_draft("z_f000002", n_boxes=1)
    run_annotate(common5 + ["--video", "z", "--start", "2"], [ord("q")])
    check(not (L5 / "z" / "z_f000002.txt").exists() and d2.exists(),
          "черновик f2: Q без подтверждения -> метка не записана, черновик на месте")

    # 5d. черновик загружен, пользователь поправил (нарисовал ещё бокс) -> Q -> сохранено с правкой
    run_annotate(common5 + ["--video", "z", "--start", "2"], [(ord("q"), lambda cb: draw_box(cb, 200, 140, 260, 200))])
    f2l = L5 / "z" / "z_f000002.txt"
    check(f2l.exists() and len(f2l.read_text(encoding="utf-8").strip().splitlines()) == 2 and not d2.exists(),
          "черновик f2 + правка + Q -> сохранено 2 bbox, черновик удалён")

    # ============ Сценарий 6: --list (батч 2: только кадры из списка) ============
    print("Сценарий 6: --list (свой список кадров)")
    sb6 = SANDBOX / "list"
    if sb6.exists():
        shutil.rmtree(sb6)
    make_frames(sb6 / "frames" / "v", n=4, prefix="v_f")
    make_frames(sb6 / "frames" / "v2", n=2, prefix="v2_f")
    L6 = sb6 / "labels"
    D6 = sb6 / "drafts"
    list6 = sb6 / "frames.txt"
    list6.write_text("v/v_f000000\nv/v_f000003\nv2/v2_f000001\n", encoding="utf-8")
    common6 = ["--frames-dir", str(sb6 / "frames"), "--labels-dir", str(L6), "--draft-dir", str(D6)]
    d6 = D6 / "v" / "v_f000000.txt"
    d6.parent.mkdir(parents=True, exist_ok=True)
    d6.write_text("0 0.3 0.3 0.1 0.1\n", encoding="utf-8")
    run_annotate(common6 + ["--all", "--list", str(list6)],
                 [ord("d"), (ord("d"), lambda cb: draw_box(cb)), (ord("q"), lambda cb: draw_box(cb))])
    check((L6 / "v" / "v_f000000.txt").exists() and not d6.exists(),
          "--list: черновик первого кадра списка принят по D")
    check(not (L6 / "v" / "v_f000001.txt").exists() and not (L6 / "v" / "v_f000002.txt").exists(),
          "--list: кадры вне списка не открывались и не тронуты")
    check((L6 / "v" / "v_f000003.txt").exists(), "--list: D -> следующий кадр из списка (f3), bbox сохранён")
    check((L6 / "v2" / "v2_f000001.txt").exists() and not (L6 / "v2" / "v2_f000000.txt").exists(),
          "--list: D на последнем кадре списка ролика v -> v2/v2_f000001 (кадр вне списка пропущен)")

    shutil.rmtree(SANDBOX, ignore_errors=True)
    print("\nИТОГ:", "annotate flow: все проверки пройдены" if ok else "annotate flow: ЕСТЬ ОШИБКИ")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
