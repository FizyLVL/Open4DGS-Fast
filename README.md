# Open4DGS Fast — GPU server kit

Оптимизированная подготовка и обучение 4D Gaussian Splatting. Результат на RTX 2070 Super, 51 кадр / 10 000 шагов: около 1:39 вместо 5:18, без Blender. Это замер одного дубля и одной машины, не обещание скорости на сервере. Серверный сценарий ориентирован на Ubuntu / NVIDIA; на арендованном сервере ещё не тестировался.

## Установка

1. Клонируйте репозиторий. Для приватного репозитория используйте свой GitHub SSH или ключ развёртывания с доступом только на чтение; не кладите ключи или токены в репозиторий и не вставляйте их в чат.
2. Проверьте `nvidia-smi`, `nvcc --version` и `uv --version`. Нужны Ubuntu, драйвер NVIDIA, CUDA Toolkit 12.8, Git, uv и компилятор C++. Инструкция по [uv](https://docs.astral.sh/uv/getting-started/installation/); детали по CUDA и native extensions в [руководстве TriGS](open4dgs-trigs/SETUP.md).
3. В корне запустите `bash install-linux.sh`. Скрипт определяет архитектуру карты (12.0 для RTX PRO 6000 Blackwell/RTX 5090), ставит версии из lockfile, ставит RoMaV2 и MEMFOF и проверяет CUDA/ядра. Если на сервере несколько разных GPU, можно явно задать `TORCH_CUDA_ARCH_LIST` для нужной карты. CUDA Toolkit, драйвер и uv скрипт не переустанавливает.
4. Веса RoMa/MEMFOF скачаются с официальных источников при первом использовании; на сервере нужен исходящий интернет. Данные загружаются отдельно от кода.

## Дубль: подготовка и обучение

Нужны синхронизированные кадры, маски, JSON калибровки Open4DGS и каталог для обучения в формате TriGS COLMAP. Для подготовки можно указать уменьшенные кадры и маски, для обучения — полный выбранный размер; проверьте соответствие калибровки обоим наборам и порядок камер. Схема и подготовка входа: [Core](open4dgs-core/README.md) и [TriGS](open4dgs-trigs/README.md). Скрипт не генерирует калибровку из сырых видео.

```bash
.venv/bin/python run_open4dgs.py run \
  --reference /data/shot01/reference_export.json \
  --images /data/shot01/prep/images --masks /data/shot01/prep/masks \
  --data /data/shot01/train --output /work/shot01-fast \
  --camera-count 34 --start 6 --end 56 --fps 25 --anchor-step 2 \
  --steps 10000 --batch-cameras 4 --holdout 30 31 32 33
```

Пример повторяет диапазон и настройки тестового дубля. Подставляйте свои кадры, число камер и отложенные индексы; если контрольных камер нет, уберите `--holdout`. `--dry-run` показывает команды без расчётов. Указывайте новый пустой каталог результата. Для отдельных стадий: `run_open4dgs.py prep --help`, `run_open4dgs.py train --help`. Сначала короткий проверочный дубль с реального рига, потом длинные; устойчивость длинных сцен и скорость на Blackwell ещё не замерялись. Две GPU лучше использовать для двух отдельных дублей — автоматическое деление одного запуска не настраивается.

```bash
.venv/bin/python run_open4dgs.py export \
  --ckpt-path /work/shot01-fast/run/trigs_ckpt.pt \
  --output-dir /work/shot01-fast/ply
```

Пересветка Splat Relight и Blender остаются отдельным этапом. Камеры, видео, рендеры, чекпоинты, окружение и ключи в репозиторий не входят.

## Лицензии и источники

[Open4DGS Core](https://github.com/ASU-NEM-Labs/open4dgs-core) — MIT; см. LICENSE в Core. Изменённая подготовка на его основе лежит в `open4dgs-fast/prep`. [Open4DGS TriGS](https://github.com/ASU-NEM-Labs/open4dgs-trigs) — AGPL-3.0; его лицензии и уведомления сохранены. Сторонние модели и зависимости устанавливаются отдельно на своих условиях.

