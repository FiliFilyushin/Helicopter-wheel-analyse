"""Лёгкий offline-аннотатор bbox для кадров (OpenCV GUI, без интернета и Label Studio).

Разметка: один bbox = одно колесо (класс wheel). Файлы сохраняются сразу в формат YOLO:
    data/labels/<video_id>/<frame>.txt   (строки "0 cx cy w h", пустой файл = кадр без колёс)

Запуск:
    python scripts/annotate.py --video mi8_01
    python scripts/annotate.py --video mi8_01 --start 40
    python scripts/annotate.py --all                # все видео из data/frames по очереди

Управление:
    ЛКМ+протяжка        нарисовать новый bbox
    ЛКМ по bbox         выбрать; протяжка внутри — переместить
    ЛКМ за уголок       изменить размер (уголки подсвечиваются при наведении)
    Delete / Backspace  удалить выбранный bbox
    C                   скопировать все bbox с предыдущего кадра (основной режим для видео!)
    X                   очистить кадр
    Z                   отменить последнее действие
    S                   сохранить текущий кадр
    D / →               следующий кадр (автосохранение)
    A / ←               предыдущий кадр (автосохранение)
    Пробел              перейти к следующему НЕразмеченному кадру (автосохранение)
    Q / Esc             выход (автосохранение)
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
    ap.add_argument("--start", type=int, default=0, help="стартовый индекс кадра в списке")
    ap.add_argument("--step", type=int, default=1, help="шаг по кадрам (2 = каждый второй)")
    ap.add_argument("--pilot", action="store_true",
                    help="размечать только кадры из data/pilot_frames.txt (отобранные, где вертолёт крупный)")
    ap.add_argument("--pilot-file", default=str(ROOT / "data" / "pilot_frames.txt"))
    args = ap.parse_args()

    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from imgio import imread_unicode

    frames_root = Path(args.frames_dir)
    labels_root = Path(args.labels_dir)

    pilot_map: dict[str, list[str]] = {}
    if args.pilot:
        pf = Path(args.pilot_file)
        if not pf.exists():
            print(f"Нет пилотного списка: {pf} (сделайте: python scripts/make_pilot_list.py)")
            return 1
        for line in pf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "/" in line:
                v, s = line.split("/", 1)
                pilot_map.setdefault(v, []).append(s)
        if not pilot_map:
            print("Пилотный список пуст.")
            return 1

    if args.all:
        vids = sorted(pilot_map) if args.pilot else sorted(p.name for p in frames_root.iterdir() if p.is_dir())
    elif args.video:
        p = Path(args.video)
        vids = [str(p) if (p.exists() and p.is_dir()) else p.name]
    else:
        ap.error("укажите --video <video_id> или --all")

    if not vids:
        print("Нет папок с кадрами в", frames_root)
        return 1

    st = {  # состояние GUI, общее для всех видео
        "boxes": [], "sel": None, "drag": None, "img": None, "scale": 1.0,
        "cur": None, "undo": [], "img_cache": {},
    }

    def load_frame(vdir: Path, img_path: Path, lbl_path: Path):
        img = imread_unicode(img_path)
        if img is None:
            raise RuntimeError(f"не читается кадр: {img_path}")
        h, w = img.shape[:2]
        boxes = []
        if lbl_path.exists():
            boxes = ac.norm_to_boxes(lbl_path.read_text(encoding="utf-8", errors="replace").splitlines(), w, h)
        scale = min(1.0, WIN_W / w, WIN_H / h)
        return img, w, h, boxes, scale

    def save_frame(state):
        if state["cur"] is None or not state["cur"]["dirty"]:
            return
        img_path, lbl_path, w, h = state["cur"]["img_path"], state["cur"]["lbl_path"], state["cur"]["w"], state["cur"]["h"]
        lines = ac.boxes_to_norm(state["boxes"], w, h)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        state["cur"]["dirty"] = False

    def to_img_xy(state, xw, yw):
        s = state["scale"]
        return xw / s, yw / s

    def on_mouse(event, xw, yw, flags, param):
        cur = st["cur"]
        if cur is None:
            return
        x, y = to_img_xy(st, xw, yw)
        W, H = cur["w"], cur["h"]
        tol = 8.0 / st["scale"]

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
        s = state["scale"]
        canvas = cv2.resize(img, (int(round(cur["w"] * s)), int(round(cur["h"] * s))), interpolation=cv2.INTER_AREA)
        hov_idx, hov_part = (None, None)
        if st["drag"] is None:
            # подсказка уголков под курсором не критична — просто подсветим выбранный
            pass
        for i, b in enumerate(state["boxes"]):
            x1, y1, x2, y2 = (int(round(v * s)) for v in b)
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
        saved = "saved" if not cur["dirty"] else "UNSAVED"
        line1 = f"{vname} | frame {cur['idx'] + 1}/{n_frames} ({cur['name']}) | boxes: {len(state['boxes'])} | {saved}"
        line2 = "draw=drag | move=drag inside | resize=corner | Del | C=copy prev | X=clear | Z=undo | S=save | A/D or arrows | Space=next empty | Q=quit"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (0, 0, 0), -1)
        cv2.putText(canvas, line1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COL_TXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
        return canvas

    # cv2.waitKeyEx: полные коды стрелок (на Windows)
    KEY_LEFT, KEY_RIGHT = 2424832, 2555904
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    quit_all = False

    for vid in vids:
        vdir = Path(vid)
        if not vdir.is_dir():
            vdir = frames_root / vid
        if not vdir.is_dir():
            print(f"[!] нет папки с кадрами: {vid}")
            continue
        vname = vdir.name
        imgs = sorted(p for p in vdir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if args.pilot:
            wanted = pilot_map.get(vname, [])
            by_stem = {p.stem: p for p in imgs}
            imgs = [by_stem[s] for s in wanted if s in by_stem]
        if not imgs:
            print(f"[!] нет кадров в {vdir}")
            continue
        ldir = labels_root / vname

        # индекс первого неразмеченного (для --all), но не раньше --start
        first = args.start
        if args.all and args.start == 0:
            for k, ip in enumerate(imgs):
                if not (ldir / f"{ip.stem}.txt").exists():
                    first = k
                    break
        first = min(max(0, first), len(imgs) - 1)

        idx = first
        cur_img_path = imgs[idx]
        img, w, h, boxes, scale = load_frame(vdir, cur_img_path, ldir / f"{cur_img_path.stem}.txt")
        st.update({"boxes": boxes, "sel": None, "drag": None, "img": img, "scale": scale, "undo": []})
        st["cur"] = {
            "vid_name": vname, "idx": idx, "n_frames": len(imgs), "name": cur_img_path.stem,
            "img_path": cur_img_path, "lbl_path": ldir / f"{cur_img_path.stem}.txt",
            "w": w, "h": h, "dirty": False,
        }

        while True:
            cv2.imshow(WIN, render(st))
            raw_key = cv2.waitKeyEx(20)
            if raw_key == -1:  # нет нажатия
                continue
            key = ord("q") if raw_key == 27 else (raw_key & 0xFF)

            cur = st["cur"]
            frame_changed = False
            if key in (ord("d"), KEY_RIGHT):  # следующий
                save_frame(st)
                new_idx = cur["idx"] + args.step
                frame_changed = new_idx < len(imgs)
                if frame_changed:
                    idx = new_idx
            elif key in (ord("a"), KEY_LEFT):  # предыдущий
                save_frame(st)
                new_idx = cur["idx"] - args.step
                frame_changed = new_idx >= 0
                if frame_changed:
                    idx = new_idx
            elif key == 32:  # space -> next empty
                save_frame(st)
                nxt = None
                for k in range(cur["idx"] + 1, len(imgs)):
                    if not (ldir / f"{imgs[k].stem}.txt").exists():
                        nxt = k
                        break
                if nxt is None:
                    print("Дальше нет неразмеченных кадров.")
                else:
                    idx = nxt
                    frame_changed = True
            elif key in (ord("s"),):
                save_frame(st)
                print(f"  сохранено: {cur['lbl_path'].name} ({len(st['boxes'])} bbox)")
                cur["dirty"] = False
            elif key in (ord("q"), 27):
                save_frame(st)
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
            elif key in (8, 46, 127, ord("e")):  # delete selected
                if st["sel"] is not None and 0 <= st["sel"] < len(st["boxes"]):
                    st["undo"].append([b[:] for b in st["boxes"]])
                    st["undo"] = st["undo"][-30:]
                    st["boxes"].pop(st["sel"])
                    st["sel"] = None
                    cur["dirty"] = True

            if frame_changed:
                ip = imgs[idx]
                img, w, h, boxes, scale = load_frame(vdir, ip, ldir / f"{ip.stem}.txt")
                st.update({"boxes": boxes, "sel": None, "drag": None, "img": img, "scale": scale, "undo": []})
                st["cur"] = {
                    "vid_name": vname, "idx": idx, "n_frames": len(imgs), "name": ip.stem,
                    "img_path": ip, "lbl_path": ldir / f"{ip.stem}.txt", "w": w, "h": h, "dirty": False,
                }
            elif quit_all:
                break

        if quit_all:
            break

    cv2.destroyAllWindows()
    print("Готово. Не забудьте проверить: python scripts/dataset_stats.py --check-frames --show-samples 20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
