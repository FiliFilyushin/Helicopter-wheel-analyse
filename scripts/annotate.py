"""Лёгкий offline-аннотатор bbox для кадров (OpenCV GUI, без интернета и Label Studio).

Разметка: один bbox = одно колесо (класс wheel). Файлы сохраняются сразу в формат YOLO:
    data/labels/<video_id>/<frame>.txt   (строки "0 cx cy w h")

Кадр без боксов = НЕразмеченный: файл метки не создаётся, кадр просто игнорируется
(в датасет не попадает). Если на кадре были боксы, а вы их все удалили — метка удаляется.

Запуск:
    python scripts/annotate.py --video mi8_01
    python scripts/annotate.py --video mi8_01 --start 40
    python scripts/annotate.py --all                # все видео из data/frames по очереди
    python scripts/annotate.py --all --pilot        # только пилотные кадры (data/pilot_frames.txt)
    python scripts/annotate.py --all --list data/extra_frames.txt   # только кадры из своего списка (батч 2)

Черновики модели (scripts/predraft_labels.py -> data/draft_labels/<video_id>/<frame>.txt):
    если финальной метки у кадра нет, а черновик есть — боксы черновика показываются в статусе
    "DRAFT (model)". D/S сохраняют их как финальную метку (черновик удаляется), правки обычные;
    X + D — кадр без колёс (игнорируется, черновик удаляется); Q без подтверждения — черновик остаётся.

Управление:
    ЛКМ+протяжка        нарисовать новый bbox
    ЛКМ по bbox         выбрать; протяжка внутри — переместить
    ЛКМ за уголок       изменить размер (уголки подсвечиваются при наведении)
    Delete / Backspace  удалить выбранный bbox
    C                   скопировать все bbox с предыдущего кадра (основной режим для видео!)
    X                   очистить кадр
    Z                   отменить последнее действие
    S                   сохранить текущий кадр (если боксов нет — кадр игнорируется)
    D / →               следующий кадр (на последнем кадре ролика — переход к следующему ролику)
    A / ←               предыдущий кадр (на первом кадре ролика — переход к предыдущему ролику)
    Пробел              к следующему НЕразмеченному кадру (в этом или следующих роликах;
                        пропущенные в этой сессии не возвращает)
    V / Tab             следующий ролик
    B                   предыдущий ролик
    Q / Esc             выход (автосохранение, если есть боксы)

Вид (зум):
    колесо мыши        приблизить/отдалить вокруг курсора (до ~6 экранных px на px кадра)
    правая кнопка+тяга панорамирование увеличенного кадра
    + / = , -           приблизить / отдалить к центру окна
    0                   сброс к «вписать в окно» (мелкие кадры растягиваются до окна)
    При переходе на другой кадр/ролик зум сбрасывается.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annot_core as ac  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

WIN = "annotate"
WIN_W, WIN_H = 1280, 760
COL_BOX = (0, 220, 0)
COL_SEL = (0, 220, 255)
COL_NEW = (255, 160, 0)
COL_TXT = (255, 255, 255)
COL_CENTER = (60, 60, 255)


def _utf8_stdout() -> None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=None, help="video_id (папка в data/frames) или путь к папке с кадрами")
    ap.add_argument("--all", action="store_true", help="пройти все видео из --frames-dir")
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--labels-dir", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--draft-dir", default=str(ROOT / "data" / "draft_labels"),
                    help="папка с черновиками меток от модели (scripts/predraft_labels.py): "
                         "если финальной метки нет, а черновик есть — боксы черновика показываются для проверки; "
                         "D/S сохраняют их как финальную метку (черновик удаляется), X+D — кадр игнорируется")
    ap.add_argument("--start", type=int, default=0, help="стартовый индекс кадра в списке")
    ap.add_argument("--step", type=int, default=1, help="шаг по кадрам (2 = каждый второй)")
    ap.add_argument("--pilot", action="store_true",
                    help="размечать только кадры из data/pilot_frames.txt (отобранные, где вертолёт крупный)")
    ap.add_argument("--pilot-file", default=str(ROOT / "data" / "pilot_frames.txt"))
    ap.add_argument("--list", default=None,
                    help="файл со своим списком кадров (<video_id>/<frame_stem> по строке), "
                         "например data/extra_frames.txt (батч 2)")
    args = ap.parse_args()

    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imread_unicode

    frames_root = Path(args.frames_dir)
    labels_root = Path(args.labels_dir)
    draft_root = Path(args.draft_dir)

    list_file = Path(args.list) if args.list else (Path(args.pilot_file) if args.pilot else None)
    use_list = list_file is not None
    pilot_map: dict[str, list[str]] = {}
    if use_list:
        if not list_file.exists():
            print(f"Нет списка кадров: {list_file} (для пилота: python scripts/make_pilot_list.py; "
                  f"батч 2: python scripts/select_extra_frames.py)")
            return 1
        for line in list_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "/" in line:
                v, s = line.split("/", 1)
                pilot_map.setdefault(v, []).append(s)
        if not pilot_map:
            print("Список кадров пуст.")
            return 1

    if args.all:
        vids = sorted(pilot_map) if use_list else sorted(p.name for p in frames_root.iterdir() if p.is_dir())
    elif args.video:
        p = Path(args.video)
        vids = [str(p) if (p.exists() and p.is_dir()) else p.name]
    else:
        ap.error("укажите --video <video_id> или --all")

    if not vids:
        print("Нет папок с кадрами в", frames_root)
        return 1

    st = {  # состояние GUI, общее для всех видео
        "boxes": [], "sel": None, "drag": None, "img": None,
        "zoom": 1.0,          # множитель к «вписать в окно» (>=1)
        "center": None,       # точка кадра (x, y) в центре окна; None = центр кадра
        "cur": None, "undo": [], "img_cache": {},
    }

    def view_geom(state=None):
        cur = (state or st)["cur"]
        s = state or st
        return ac.view_geom(cur["w"], cur["h"], s["zoom"], s["center"], WIN_W, WIN_H)

    def load_frame(vdir: Path, img_path: Path, lbl_path: Path, draft_path: Path | None = None):
        img = imread_unicode(img_path)
        if img is None:
            raise RuntimeError(f"не читается кадр: {img_path}")
        h, w = img.shape[:2]
        boxes = []
        from_draft = False
        if lbl_path.exists():
            boxes = ac.norm_to_boxes(lbl_path.read_text(encoding="utf-8", errors="replace").splitlines(), w, h)
        elif draft_path is not None and draft_path.exists():
            boxes = ac.norm_to_boxes(draft_path.read_text(encoding="utf-8", errors="replace").splitlines(), w, h)
            from_draft = bool(boxes)
        return img, w, h, boxes, from_draft

    def reset_view():
        st["zoom"] = 1.0
        st["center"] = None

    def set_zoom(factor, anchor=None):
        cur = st["cur"]
        if cur is None:
            return
        z, c = ac.zoom_view(cur["w"], cur["h"], st["zoom"], st["center"], factor, anchor, WIN_W, WIN_H)
        st["zoom"], st["center"] = z, c

    def save_frame(state):
        """Сохранить кадр: метка пишется, только если на кадре есть боксы.

        Кадр без боксов считается НЕразмеченным и игнорируется (файл метки не создаётся;
        если раньше он был — удаляется). Черновик модели при сохранении/очистке кадра удаляется.
        """
        cur = state["cur"]
        if cur is None or not (cur["dirty"] or cur.get("draft")):
            return
        lbl_path, w, h = cur["lbl_path"], cur["w"], cur["h"]
        lines = ac.boxes_to_norm(state["boxes"], w, h)
        if lines:
            lbl_path.parent.mkdir(parents=True, exist_ok=True)
            lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        elif lbl_path.exists():
            lbl_path.unlink()
        dp = cur.get("draft_path")
        if dp is not None:
            try:
                if dp.exists():
                    dp.unlink()
            except OSError:
                pass
        cur["dirty"] = False
        cur["draft"] = False

    def on_mouse(event, xw, yw, flags, param):
        cur = st["cur"]
        if cur is None:
            return
        W, H = cur["w"], cur["h"]

        # --- зум колесом мыши вокруг курсора ---
        if event == cv2.EVENT_MOUSEWHEEL:
            delta = int(flags) >> 16  # cv2 на Windows кладёт дельту колеса в старшие 16 бит flags
            if delta != 0:
                set_zoom(1.25 if delta > 0 else 1.0 / 1.25, anchor=(xw, yw))
            return

        g = view_geom()
        x, y = ac.screen_to_image(g, xw, yw)
        tol = 8.0 / min(g["sx"], g["sy"])

        # --- панорамирование правой кнопкой мыши ---
        if event == cv2.EVENT_RBUTTONDOWN:
            st["drag"] = {"mode": "pan", "xw": xw, "yw": yw}
            return
        if event == cv2.EVENT_RBUTTONUP:
            if st["drag"] is not None and st["drag"]["mode"] == "pan":
                st["drag"] = None
            return
        if event == cv2.EVENT_MOUSEMOVE and st["drag"] is not None and st["drag"]["mode"] == "pan":
            d = st["drag"]
            g = view_geom()
            st["center"] = ac.pan_view(W, H, st["zoom"], st["center"], xw - d["xw"], yw - d["yw"], WIN_W, WIN_H)
            d["xw"], d["yw"] = xw, yw
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            idx, part = ac.hit_test(st["boxes"], x, y, tol=tol)
            if idx is None:
                st["undo"].append([b[:] for b in st["boxes"]])
                st["undo"] = st["undo"][-30:]
                st["boxes"].append([x, y, x, y])
                st["sel"] = len(st["boxes"]) - 1
                st["drag"] = {"mode": "new", "idx": st["sel"], "x0": x, "y0": y}
            elif part == "inside":
                st["sel"] = idx
                st["undo"].append([b[:] for b in st["boxes"]])
                st["undo"] = st["undo"][-30:]
                st["drag"] = {"mode": "move", "idx": idx, "x0": x, "y0": y, "orig": st["boxes"][idx][:]}
            else:
                st["sel"] = idx
                st["undo"].append([b[:] for b in st["boxes"]])
                st["undo"] = st["undo"][-30:]
                st["drag"] = {"mode": "resize", "idx": idx, "part": part}
            cur["dirty"] = True

        elif event == cv2.EVENT_MOUSEMOVE and st["drag"] is not None:
            d = st["drag"]
            if d["mode"] == "new":
                st["boxes"][d["idx"]] = ac.clamp_box([d["x0"], d["y0"], x, y], W, H)
            elif d["mode"] == "move":
                ob = d["orig"]
                dx, dy = x - d["x0"], y - d["y0"]
                Wb, Hb = ob[2] - ob[0], ob[3] - ob[1]
                nx1 = min(max(0.0, ob[0] + dx), W - Wb)
                ny1 = min(max(0.0, ob[1] + dy), H - Hb)
                st["boxes"][d["idx"]] = [nx1, ny1, nx1 + Wb, ny1 + Hb]
            elif d["mode"] == "resize":
                st["boxes"][d["idx"]] = ac.resize_box(st["boxes"][d["idx"]], d["part"], x, y, W, H)

        elif event == cv2.EVENT_LBUTTONUP and st["drag"] is not None:
            d = st["drag"]
            st["drag"] = None
            if d["mode"] == "new":
                b = st["boxes"][d["idx"]]
                if (b[2] - b[0]) < 3 or (b[3] - b[1]) < 3:  # случайный клик — убираем
                    st["boxes"].pop(d["idx"])
                    st["sel"] = None

    def render(state):
        cur = state["cur"]
        img = state["img"]
        g = ac.view_geom(cur["w"], cur["h"], state["zoom"], state["center"], WIN_W, WIN_H)
        ix0, iy0, cw, ch = g["ix0"], g["iy0"], g["cw"], g["ch"]
        sx, sy = g["sx"], g["sy"]
        crop = img[iy0:iy0 + ch, ix0:ix0 + cw]
        s_min = min(sx, sy)
        if s_min < 1.0:
            interp = cv2.INTER_AREA
        elif max(sx, sy) > 2.0:
            interp = cv2.INTER_CUBIC
        else:
            interp = cv2.INTER_LINEAR
        canvas = cv2.resize(crop, (g["VW"], g["VH"]), interpolation=interp)

        for i, b in enumerate(state["boxes"]):
            x1 = int(round((b[0] - ix0) * sx))
            y1 = int(round((b[1] - iy0) * sy))
            x2 = int(round((b[2] - ix0) * sx))
            y2 = int(round((b[3] - iy0) * sy))
            selected = (i == state["sel"])
            col = COL_SEL if selected else COL_BOX
            if st["drag"] is not None and st["drag"]["mode"] == "new" and i == st["drag"]["idx"]:
                col = COL_NEW
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
            if selected:
                for (px, py) in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                    cv2.rectangle(canvas, (px - 4, py - 4), (px + 4, py + 4), COL_SEL, -1)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(canvas, (cx, cy), 3, COL_CENTER, -1)
            cv2.putText(canvas, str(i), (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

        vname = cur["vid_name"]
        n_frames = cur["n_frames"]
        if cur["dirty"]:
            status = "UNSAVED (draft edited)" if cur.get("draft") else "UNSAVED"
        elif cur.get("draft"):
            status = "DRAFT (model): D=accept | X=ignore"
        elif state["boxes"]:
            status = "saved"
        elif cur["lbl_path"].exists():
            status = "saved"
        else:
            status = "не размечен (пропуск)"
        zoom_txt = f"zoom x{g['zoom']:.1f}"
        if g["zoom"] > 1.0:
            zoom_txt += " (0=fit)"
        line1 = (f"[ролик {cur.get('vid_pos', '?')}] {vname} | кадр {cur['idx'] + 1}/{n_frames} "
                 f"| boxes: {len(state['boxes'])} | {zoom_txt} | {status}")
        line2 = ("draw=LMB | move/resize=box | Del | C=copy prev | X=clear | Z=undo | S=save | A/D frame | "
                 "Space unannot | V/B video | Q quit | wheel=zoom | RMB=pan | 0=fit")
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (0, 0, 0), -1)
        cv2.putText(canvas, line1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COL_TXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        return canvas

    # cv2.waitKeyEx: полные коды стрелок (на Windows)
    KEY_LEFT, KEY_RIGHT = 2424832, 2555904
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    quit_all = False
    skipped: set[str] = set()  # кадры, пройденные без боксов в этой сессии (чтобы Space не возвращался к ним)

    # --- собираем список роликов (папка, кадры, папка меток) ---
    entries = []
    for vid in vids:
        vdir = Path(vid)
        if not vdir.is_dir():
            vdir = frames_root / vid
        if not vdir.is_dir():
            print(f"[!] нет папки с кадрами: {vid}")
            continue
        vname = vdir.name
        imgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if use_list:
            wanted = pilot_map.get(vname, [])
            by_stem = {p.stem: p for p in imgs}
            imgs = [by_stem[s] for s in wanted if s in by_stem]
        if not imgs:
            print(f"[!] нет кадров в {vdir}")
            continue
        entries.append({"vdir": vdir, "vname": vname, "imgs": imgs, "ldir": labels_root / vname,
                        "ddir": draft_root / vname})
    n_videos = len(entries)
    if n_videos == 0:
        print("Нет роликов с кадрами.")
        return 1

    def first_unannotated(entry, after: int = -1):
        """Индекс первого неразмеченного (и не пропущенного в сессии) кадра после `after` (или -1 = с начала)."""
        for k in range(after + 1, len(entry["imgs"])):
            st_k = entry["imgs"][k].stem
            if not (entry["ldir"] / f"{st_k}.txt").exists() and st_k not in skipped:
                return k
        return None

    def open_video(vi: int, start_idx: int | None = None, initial: bool = False):
        """Открыть ролик vi на кадре start_idx.

        Если start_idx не задан: при первом открытии учитывается --start, иначе (и при --all)
        открывается первый неразмеченный кадр (или 0, если всё размечено).
        """
        e = entries[vi]
        vdir, vname, imgs, ldir, ddir = e["vdir"], e["vname"], e["imgs"], e["ldir"], e["ddir"]
        if start_idx is None:
            if initial and args.start:
                start_idx = args.start
            else:
                k = first_unannotated(e) if args.all else 0
                start_idx = 0 if k is None else k
        start_idx = min(max(0, start_idx), len(imgs) - 1)
        idx = start_idx
        ip = imgs[idx]
        dpath = ddir / f"{ip.stem}.txt"
        img, w, h, boxes, from_draft = load_frame(vdir, ip, ldir / f"{ip.stem}.txt", dpath)
        st.update({"boxes": boxes, "sel": None, "drag": None, "img": img, "undo": [],
                   "zoom": 1.0, "center": None})
        st["cur"] = {
            "vid_name": vname, "idx": idx, "n_frames": len(imgs), "name": ip.stem,
            "img_path": ip, "lbl_path": ldir / f"{ip.stem}.txt", "draft_path": dpath,
            "w": w, "h": h, "dirty": False, "draft": from_draft,
            "vid_pos": f"{vi + 1}/{n_videos}",
        }
        return e, idx

    vi = 0
    if args.all and not args.start:
        # при --all стартуем с первого ролика, где есть неразмеченные кадры
        picked = next((k for k in range(n_videos) if first_unannotated(entries[k]) is not None), None)
        if picked is None:
            print("Все кадры размечены — нечего размечать.")
            cv2.destroyAllWindows()
            return 0
        vi = picked
    entry, idx = open_video(vi, initial=True)

    while not quit_all:
        vdir, vname, imgs, ldir, ddir = entry["vdir"], entry["vname"], entry["imgs"], entry["ldir"], entry["ddir"]
        cv2.imshow(WIN, render(st))
        raw_key = cv2.waitKeyEx(20)
        if raw_key == -1:  # нет нажатия
            continue
        key = ord("q") if raw_key == 27 else (raw_key & 0xFF)

        cur = st["cur"]
        frame_changed = False
        goto_video = 0  # +1 следующий ролик, -1 предыдущий

        if key in (ord("d"), KEY_RIGHT):  # следующий кадр
            save_frame(st)
            if not (ldir / f"{imgs[cur['idx']].stem}.txt").exists():
                skipped.add(imgs[cur["idx"]].stem)
            new_idx = cur["idx"] + args.step
            if new_idx < len(imgs):
                idx = new_idx
                frame_changed = True
            elif vi + 1 < n_videos:
                print(f"  конец ролика {cur.get('vid_pos')} -> следующий ролик")
                goto_video = 1
            else:
                print("  это последний кадр последнего ролика (Q — выход)")
        elif key in (ord("a"), KEY_LEFT):  # предыдущий кадр
            save_frame(st)
            if not (ldir / f"{imgs[cur['idx']].stem}.txt").exists():
                skipped.add(imgs[cur["idx"]].stem)
            new_idx = cur["idx"] - args.step
            if new_idx >= 0:
                idx = new_idx
                frame_changed = True
            elif vi > 0:
                print(f"  начало ролика {cur.get('vid_pos')} -> предыдущий ролик")
                goto_video = -1
            else:
                print("  это первый кадр первого ролика")
        elif key == ord("v") or raw_key == 9:  # V / Tab — следующий ролик
            save_frame(st)
            if not (ldir / f"{imgs[cur['idx']].stem}.txt").exists():
                skipped.add(imgs[cur["idx"]].stem)
            if vi + 1 < n_videos:
                goto_video = 1
            else:
                print("  это последний ролик")
        elif key == ord("b"):  # B — предыдущий ролик
            save_frame(st)
            if not (ldir / f"{imgs[cur['idx']].stem}.txt").exists():
                skipped.add(imgs[cur["idx"]].stem)
            if vi > 0:
                goto_video = -1
            else:
                print("  это первый ролик")
        elif key == 32:  # Space -> следующий неразмеченный кадр (в этом или следующих роликах)
            save_frame(st)
            if not (ldir / f"{imgs[cur['idx']].stem}.txt").exists():
                skipped.add(imgs[cur["idx"]].stem)
            nxt = first_unannotated(entry, after=cur["idx"])
            if nxt is not None:
                idx = nxt
                frame_changed = True
            else:
                found = None
                for dvi in range(vi + 1, n_videos):
                    k = first_unannotated(entries[dvi])
                    if k is not None:
                        found = (dvi, k)
                        break
                if found is None:
                    print("Больше нет неразмеченных кадров.")
                else:
                    vi, k = found
                    entry, idx = open_video(vi, start_idx=k)
                    continue
        elif key in (ord("+"), ord("=")):  # приблизить к центру окна
            set_zoom(1.25)
        elif key in (ord("-"), ord("_")):  # отдалить
            set_zoom(1.0 / 1.25)
        elif key == ord("0"):  # сброс к «вписать в окно»
            reset_view()
        elif key in (ord("s"),):
            if st["boxes"]:
                save_frame(st)
                print(f"  сохранено: {cur['lbl_path'].name} ({len(st['boxes'])} bbox)")
            elif cur["dirty"]:
                save_frame(st)  # удалит прежнюю метку, если она была
                print("  кадр без боксов — метка удалена, кадр игнорируется")
            else:
                print("  кадр без боксов — не сохраняется (игнорируется)")
            cur["dirty"] = False
        elif key in (ord("q"), 27):
            if cur["dirty"]:
                save_frame(st)
            elif cur.get("draft"):
                print("  черновик не подтверждён (D — принять, X — игнорировать) — вышел без сохранения")
            quit_all = True
            break
        elif key == ord("c"):  # копировать с предыдущего кадра
            prev_lbl = ldir / f"{imgs[cur['idx'] - 1].stem}.txt" if cur["idx"] > 0 else None
            if prev_lbl is not None and prev_lbl.exists():
                st["undo"].append([b[:] for b in st["boxes"]])
                st["undo"] = st["undo"][-30:]
                st["boxes"] = ac.norm_to_boxes(prev_lbl.read_text(encoding="utf-8", errors="replace").splitlines(), cur["w"], cur["h"])
                st["sel"] = None
                cur["dirty"] = True
            else:
                print("Нет метки на предыдущем кадре.")
        elif key == ord("x"):
            st["undo"].append([b[:] for b in st["boxes"]])
            st["undo"] = st["undo"][-30:]
            st["boxes"] = []
            st["sel"] = None
            cur["dirty"] = True
        elif key == ord("z"):
            if st["undo"]:
                st["boxes"] = st["undo"].pop()
                st["sel"] = None
                cur["dirty"] = True
        elif key in (8, 46, 127):  # delete selected (Backspace / Delete)
            if st["sel"] is not None and 0 <= st["sel"] < len(st["boxes"]):
                st["undo"].append([b[:] for b in st["boxes"]])
                st["undo"] = st["undo"][-30:]
                st["boxes"].pop(st["sel"])
                st["sel"] = None
                cur["dirty"] = True

        if goto_video:
            vi += goto_video
            entry, idx = open_video(vi)
        elif frame_changed:
            ip = imgs[idx]
            dpath = ddir / f"{ip.stem}.txt"
            img, w, h, boxes, from_draft = load_frame(vdir, ip, ldir / f"{ip.stem}.txt", dpath)
            st.update({"boxes": boxes, "sel": None, "drag": None, "img": img, "undo": [],
                       "zoom": 1.0, "center": None})
            st["cur"] = {
                "vid_name": vname, "idx": idx, "n_frames": len(imgs), "name": ip.stem,
                "img_path": ip, "lbl_path": ldir / f"{ip.stem}.txt", "draft_path": dpath,
                "w": w, "h": h, "dirty": False, "draft": from_draft,
                "vid_pos": f"{vi + 1}/{n_videos}",
            }

    cv2.destroyAllWindows()
    print("Готово. Не забудьте проверить: python scripts/dataset_stats.py --check-frames --show-samples 20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
