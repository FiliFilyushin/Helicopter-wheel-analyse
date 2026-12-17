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
  add_video.py         добавить видео в videos.csv (авто-параметры)
  extract_frames.py    нарезка кадров для разметки
  annotate.py          встроенный offline-аннотатор bbox (OpenCV, без интернета)
  annot_core.py        чистая логика аннотатора (тесты: test_annot_core.py)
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

Окружение уже создано: `.venv` (Python 3.13, torch 2.7.1+cu118, Ultralytics).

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
