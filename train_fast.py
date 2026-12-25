"""Обучение Open4DGS с видимым ходом подготовки сцены: печатает каждый шаг, время и видеопамять."""
import functools
import sys
import time

import torch
from trigs.init import from_colmap as build

NAMES = {"_knn_distance": "расстояния между точками", "_radius_ball_centroid": "группы соседей",
         "local_knn_indices": "ближайшие соседи", "fit_local_twist": "повороты",
         "smooth_accelerations": "ускорения", "fit_bezier_to_acceleration": "кривые движения"}


def memory():
    if not torch.cuda.is_available():
        return ""
    free, total = torch.cuda.mem_get_info()
    return f", видеопамять занята {(total - free) / 2**30:.1f} из {total / 2**30:.1f} ГБ"


def watched(func, title):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"[сцена] {title}: {time.time() - start:.1f} с{memory()}", file=sys.stderr, flush=True)
        return result
    return inner


for name, title in NAMES.items():
    if hasattr(build, name):
        setattr(build, name, watched(getattr(build, name), title))

from trigs.cli import train_from_colmap

if __name__ == "__main__":
    print(f"[сцена] начинаю{memory()}", file=sys.stderr, flush=True)
    train_from_colmap.main()
