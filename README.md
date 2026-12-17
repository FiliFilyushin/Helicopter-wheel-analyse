# Распознавание центров колёс вертолёта при посадке на палубу

Офлайн- и потоковая (реальное время) детекция колёс вертолёта на видео с оценкой координат
центра каждого колеса. Результат — временной ряд `(frame, time, wheel_id, x, y)` для задачи
стабилизации вертолёта при посадке на палубу корабля.

## Идея решения

1. **YOLO-детектор** (Ultralytics, один класс `wheel`) находит каждое видимое колесо.
2. Центр колеса = центр bbox; **ByteTrack** присваивает колесу стабильный `wheel_id`.
3. **One-Euro filter** сглаживает траекторию центра (без лага на резких движениях).
4. Для файлов короткие пропуски (окклюзия, размытие) **линейно интерполируются**
   (строки с `origin=interpolated`, до `--max-gap` кадров).
5. Выход: размеченное видео + CSV с координатами + `meta.json`.

## Структура проекта

```
data/
  raw_videos/        исходные видео (скачанные ролики)
  videos.csv         таблица видео: id, источник, вертолёт, ракурс, условия, сплит
  frames/<vid>/      нарезанные кадры для разметки (+ frames.csv, meta.json)
  labels/<vid>/      разметка YOLO (txt на кадр)
  dataset/           собранный датасет (images/, labels/, dataset.yaml, split_info.json)
docs/
  annotation_guide.md               правила разметки
  label_studio_labeling_config.xml  шаблон проекта Label Studio (если размечать там)
scripts/
  check_env.py         проверка окружения/CUDA и бенчмарк YOLO
  search_rutube.py     поиск роликов-кандидатов через API Rutube (YouTube недоступен)
  register_videos.py   регистрация скачанных видео в data/videos.csv + авто-сплит
  split_videos.py      пересчёт сплита train/val/test по видео (по длительности)
  preview_videos.py    контактные листы (превью) роликов -> outputs/previews
  screen_videos.py     COCO-предфильтр: где техника крупная
  screen_world.py      YOLO-World: насколько крупный вертолёт в кадре
  make_pilot_list.py   пилотный список кадров data/pilot_frames.txt
  add_video.py         добавить видео в videos.csv (авто-параметры)
  extract_frames.py    нарезка кадров для разметки
  annotate.py          встроенный offline-аннотатор bbox (OpenCV)
  annot_core.py        чистая логика аннотатора (тесты: test_annot_core.py)
  imgio.py             юникод-безопасные imread/imwrite
  import_labels.py     импорт экспорта YOLO из Label Studio
  dataset_stats.py     статистика/проверка разметки, контрольные картинки
  prepare_dataset.py   сборка датасета и сплита ПО ВИДЕО
  train.py             обучение
  evaluate.py          метрики + ошибка центра колеса
  detect_wheels.py     инференс: видеофайл или поток (камера/RTSP) -> видео + CSV
  smoke_test.py        синтетический smoke-тест всего пайплайна без реальных данных
tools/               yt-dlp.exe (скачивание видео с Rutube и др.)
wheels/              заранее скачанные pip-колёса (для установки без ожидания сети)
runs/                результаты обучения (чекпоинты, кривые)
outputs/             результаты инференса
```

## Быстрый старт

Окружение: `C:\Users\maksf\venvs\heli_wheels` (Python 3.13, torch 2.7.1+cu118, torchvision 0.22.1+cu118,
ultralytics 8.4.244, opencv 5.1). В проекте `.venv` — симлинк (junction) на него: на диске E: мало места.

Проверено на этом ПК: CUDA доступна (GTX 970, sm_52, 4 ГБ), YOLO11n predict 1920×1080 @ imgsz=640 —
~17 мс/кадр (~58 FPS).

### Текущее состояние (что уже сделано)

- 20 видео посадок на палубу скачано в `data/raw_videos/` (Rutube), зарегистрированы в `data/videos.csv`,
  сплит по видео (`scripts/split_videos.py`): train ~68% / val ~16% / test ~16% по длительности.
  Ролик `09c05a74…` (самолёты на авианосце, не вертолёт) исключён и перемещён в `data/rejected/`.
- Кадры нарезаны с частотой 1 кадр/с -> `data/frames/<video_id>/` (3343 кадра).
- Превью роликов: `outputs/previews/<video_id>.jpg` (сетка 9 кадров с таймкодами).
- Предфильтр `data/screening.csv` (COCO) и `data/world_helicopter.csv` (YOLO-World, где вертолёт крупный).
- Пилотный список на разметку: `data/pilot_frames.txt` (185 кадров, ~10 на ролик, 20 роликов).
- Smoke-тест всего пайплайна на синтетике: `scripts/smoke_test.py` — проходит.

### Результаты первого baseline (разметка 118 кадров / 324 bbox, 16 роликов)

Обучены две модели YOLO11n (60 эпох, ~3 мин на GTX 970, batch 8/4):

| Модель | imgsz | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 | ошибка центра (test, conf 0.15) |
|---|---|---|---|---|---|---|
| `yolo11n_640` | 640 | 0.537 | 0.283 | 0.610 | 0.320 | медиана 1.55 px (0.15% ширины), p95 8.3 px, PCK@2% 100% |
| `yolo11n_960` | 960 | 0.610 | 0.355 | — | — | на test просел (val лучше, test хуже) |

- При `conf 0.15` на test: P 0.67, R 0.68, F1 0.67 (при 0.25 recall падает до 0.53 — модель часто неуверена в мелких колёсах).
- `detect_wheels.py` по умолчанию использует `conf 0.15` — это подняло покрытие кадров детекциями на тестовом ролике `637e9d7f…` с 2180 до 2464 из 4477 кадров.
- Пример результата: `outputs/637e9d7fd45a9dcdb15d26825cce28f0/` — `*_annotated.mp4`, `*_tracks.csv`, `*_meta.json`
  (48 FPS обработки, инференс ~17 мс/кадр).

Что улучшать дальше: recall (модель пропускает часть колёс, особенно мелких) и устойчивость треков (ByteTrack даёт 233 трека, из них 36 длиннее 30 кадров). Основное — больше размеченных кадров, особенно мелких колёс и сложных условий (шторм, размытие).

### Следующий шаг: пилотная разметка (нужны ваши глаза)

```powershell
# открыть аннотатор на пилотных кадрах (по очереди все ролики)
.\.venv\Scripts\python.exe scripts\annotate.py --all --pilot
# или по одному ролику:
.\.venv\Scripts\python.exe scripts\annotate.py --video 6050b24a6b3d96e82060341d94790b8a --pilot
```

В аннотаторе: протяжка ЛКМ — новый bbox вокруг колеса; `S` — сохранить; кадр без боксов не сохраняется и игнорируется;
`D`/`→` — следующий кадр (на последнем — следующий ролик); `A`/`←` — предыдущий (на первом — предыдущий ролик);
`V`/`Tab` — следующий ролик; `B` — предыдущий ролик; `Delete` — удалить выбранный; `X` — очистить кадр;
`Пробел` — следующий неразмеченный; `Q` — выход. Зум: колесо мыши — вокруг курсора, правая кнопка + протяжка —
панорама, `+`/`-` — приблизить/отдалить, `0` — сброс к «вписать в окно». Подробно — `docs/annotation_guide.md`.

После разметки пилота (~150–200 кадров) — обучение первого baseline, разбор ошибок и доразметка
с предсказаниями модели в качестве черновика (active learning).

### Полный цикл (когда разметка есть)

```powershell
# 1. Проверка окружения и скорости на GPU
.\.venv\Scripts\python.exe scripts\check_env.py

# 2. Добавить видео в таблицу (сплит по видео!)
.\.venv\Scripts\python.exe scripts\add_video.py data\raw_videos\mi8_01.mp4 --helicopter "Ми-8" --view deck --conditions clear --split train

# 3. Нарезать кадры для разметки (2 кадра/с)
.\.venv\Scripts\python.exe scripts\extract_frames.py --all-raw --fps 2

# 4. Разметить (встроенный аннотатор, см. docs/annotation_guide.md):
.\.venv\Scripts\python.exe scripts\annotate.py --all
#    ...или в Label Studio -> Export YOLO zip -> import_labels.py --export export.zip

# 5. Проверить разметку
.\.venv\Scripts\python.exe scripts\dataset_stats.py --check-frames --show-samples 20

# 6. Собрать датасет (сплит по видео из data/videos.csv)
.\.venv\Scripts\python.exe scripts\prepare_dataset.py

# 7. Обучить
.\.venv\Scripts\python.exe scripts\train.py --name yolo11n_640

# 8. Оценить на test
.\.venv\Scripts\python.exe scripts\evaluate.py --model runs\train\yolo11n_640\weights\best.pt --split test

# 9. Инференс
.\.venv\Scripts\python.exe scripts\detect_wheels.py --source data\raw_videos\mi8_01.mp4 --model runs\train\yolo11n_640\weights\best.pt
```

## Выходные данные `detect_wheels.py`

`outputs/<video>/<video>_tracks.csv`:

| колонка | смысл |
|---|---|
| `frame`, `time_sec` | номер кадра в исходном видео и время |
| `wheel_id` | id колеса (трек), стабильный в пределах ролика |
| `x`, `y` | итоговый центр: сглаженный (detected) или линейный (interpolated) |
| `raw_x`, `raw_y` | несглаженный центр bbox (для диагностики) |
| `x1, y1, x2, y2` | bbox |
| `conf` | уверенность детекции (пусто для interpolated) |
| `origin` | `detected` или `interpolated` |

`outputs/<video>/<video>_annotated.mp4` — видео с bbox (зелёный — детекция, оранжевый — интерполяция),
центрами (красная точка), id и уверенностью.

`outputs/<video>/<video>_meta.json` — параметры запуска, время инференса, FPS обработки, статистика.

## Метрики (`evaluate.py`)

- mAP50, mAP50-95, precision, recall (Ultralytics val);
- precision/recall/F1 сопоставления pred↔GT по IoU ≥ 0.25;
- ошибка центра: медиана / среднее / p95 / p99 в px и в % от ширины кадра;
- PCK@2%, PCK@5% — доля найденных колёс с центром в радиусе 2% / 5% ширины кадра.

## Принципы

- **Сплит train/val/test — строго по видео.** Кадры одного ролика не попадают в разные сплиты —
  иначе метрики завышаются и модель не обобщается на «любое видео».
- Разметка: одно колесо = один bbox; частично перекрытые размечаем по видимой части; полностью
  скрытые/неразличимые — пропускаем (подробно: `docs/annotation_guide.md`).
- Обучение и инференс — на локальной GTX 970 (torch 2.7.1+cu118 — последняя ветка с поддержкой Maxwell sm_52).
