"""Обучение Open4DGS: те же настройки и формулы, быстрее подача кадров и SSIM.

Обычный запуск принимает аргументы trigs.cli.train_from_colmap. Переменные среды:
  FAST_DATA=0 / FAST_SSIM=0   вернуть исходную подачу кадров / исходный SSIM
  TRAIN_STOP=N                остановиться после N шагов (расписание остаётся на полное число шагов)
  TRAIN_LATE=файл.pt          начать с параметров готовой модели и полного SH: замер поздней стадии
  TRAIN_PROFILE=1             время по частям шага с синхронизацией видеокарты
  TRAIN_REPORT=файл.json      куда записать замер
"""
import json
import os
import random
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

FAST_DATA, FAST_SSIM = os.environ.get("FAST_DATA", "1") != "0", os.environ.get("FAST_SSIM", "1") != "0"
STOP, LATE = int(os.environ.get("TRAIN_STOP", 0)), os.environ.get("TRAIN_LATE")
PROFILE, REPORT = os.environ.get("TRAIN_PROFILE") == "1", os.environ.get("TRAIN_REPORT")
AHEAD, THREADS = 8, int(os.environ.get("TRAIN_THREADS", 3))


class Stop(Exception):
    pass


class Frames:
    """Кадры эталона читаются заранее в фоне. Порядок выбора кадров и камер тот же:
    пары тянутся из того же генератора random, только на несколько шагов раньше."""

    def __init__(self, cli, trainer):
        self.cli, self.pool, self.lock = cli, ThreadPoolExecutor(THREADS, "frames"), threading.Lock()
        self.wait = self.misses = self.asked = 0
        self.source, self.queue = None, deque()
        self.draw, self.original = trainer._draw_official_camera_batch, cli._DatasetGTImages._get
        me = self

        def get(gt, frame, cam):
            me.source = gt
            t = time.perf_counter()
            image = me.job(gt, (int(frame), int(cam))).result()
            me.wait += time.perf_counter() - t
            me.asked += 1
            return image

        def draw(frames, views, batch, **k):
            while len(me.queue) < AHEAD:
                item = me.draw(frames, views, batch, **k)
                me.queue.append(item)
                if me.source is not None:
                    for cam in item[1]:
                        me.job(me.source, (int(item[0]), int(cam)))
            return me.queue.popleft()

        cli._DatasetGTImages._get = get
        trainer._draw_official_camera_batch = draw

    def job(self, gt, key):
        with self.lock:
            f = gt._cache.get(key)
            if f is not None:
                gt._cache.move_to_end(key)
                return f
            self.misses += 1
            f = gt._cache[key] = self.pool.submit(self.load, gt, key)
            while len(gt._cache) > gt._cache_size:
                gt._cache.popitem(last=False)
            return f

    def load(self, gt, key):
        """Те же uint8, что даёт FreeTimeDataset, без перевода кадра на видеокарту, во float и обратно."""
        import torchvision.io as tv
        data = gt._dataset
        cam, frame = data.pairs[gt._item_idx[key]]
        path = data._get_image_path(data.parser.campaths[cam], data.start_frame + frame)
        plain = (path.lower().endswith(".png") and data.parser.factor == 1 and data.patch_size is None
                 and len(data.parser.params_dict[data.parser.camera_ids[cam]]) == 0)
        if not plain:
            with self.lock:                       # редкий случай: считаем исходным кодом
                return gt._to_uint8_hwc(data[gt._item_idx[key]]["image"])
        image = tv.decode_png(tv.read_file(path), mode=tv.ImageReadMode.RGB)
        if image.numel() and int(image.max()) <= 2:   # так же поступает _to_uint8_hwc с почти чёрным кадром
            image = image.float().mul(255).round().clamp(0, 255).to(torch.uint8)
        return image.permute(1, 2, 0).contiguous()


class Sections:
    """Время частей шага. С синхронизацией, поэтому сам шаг немного медленнее обычного."""

    def __init__(self):
        self.sec, self.stack = {}, []

    def wrap(self, name, func):
        def inner(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            self.stack.append(0.)
            try:
                return func(*a, **k)
            finally:
                torch.cuda.synchronize()
                full = time.perf_counter() - t
                own = full - self.stack.pop()
                if self.stack:
                    self.stack[-1] += full
                self.sec[name] = self.sec.get(name, 0.) + own
        return inner


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import train_fast                              # печать хода подготовки сцены, как в эталоне
    from trigs.cli import train_from_colmap as cli
    from trigs.core import trainer as T
    from trigs.strategy import motion_guided_relocation as M
    if FAST_SSIM:
        import torchmetrics.functional as tf
        import torchmetrics.image as ti
        from ssim_fast import structural_similarity_index_measure as ssim
        tf.structural_similarity_index_measure = ti.structural_similarity_index_measure = ssim
    frames = Frames(cli, T) if FAST_DATA else None
    Trainer, marks, losses, parts = T.TrigsTrainer, [], [], Sections()

    if FAST_DATA:
        subset = Trainer._evaluate_psnr_subset

        def evaluate(self, *a, **k):               # контрольные кадры тоже читаем заранее
            if frames.source is not None:
                for frame, cam in k.get("eval_pairs", ()):
                    frames.job(frames.source, (int(frame), int(cam)))
            return subset(self, *a, **k)
        Trainer._evaluate_psnr_subset = evaluate

    if STOP or LATE or PROFILE:
        steps, photo, loop = T.trange, Trainer._photometric_losses, Trainer._train_loop

        def limited(n, **k):
            for i in steps(n, **k):
                torch.cuda.synchronize()
                marks.append(time.perf_counter())
                if i == 20:                        # первые шаги прогревают память и ядра
                    parts.sec.clear()
                    torch.cuda.reset_peak_memory_stats()
                    if frames:
                        frames.wait = frames.misses = frames.asked = 0
                if STOP and i >= STOP:
                    raise Stop
                yield i

        def photometric(self, *a, **k):
            out = photo(self, *a, **k)
            losses.append(out[0].detach())
            return out

        def train_loop(self, params, *a, **k):
            if LATE:
                late = torch.load(LATE, map_location="cpu", weights_only=False)
                late = late.get("params", late)
                with torch.no_grad():
                    for name, p in params.items():
                        p.data.copy_(late[name].to(p.device).reshape(p.shape))
                T._sh_degree_for_step = lambda config, step, top: top
                print(f"[замер] поздняя стадия: {len(params['means']):,} гауссиан из {LATE}", flush=True)
            return loop(self, params, *a, **k)
        T.trange, Trainer._photometric_losses, Trainer._train_loop = limited, photometric, train_loop

    if PROFILE:
        for owner, name, title in ((cli._DatasetGTImages, "_get", "кадр эталона: диск и распаковка"),
                                   (Trainer, "_active_idx_for_time", "выбор активных"), (Trainer, "_render", "рендер"),
                                   (Trainer, "_photometric_losses", "потери L1 и SSIM"),
                                   (torch.Tensor, "backward", "обратный проход"), (torch.optim.Adam, "step", "Adam"),
                                   (Trainer, "_compute_knn", "соседи"), (Trainer, "_post_step_safety_clamp", "ограничения"),
                                   (M.MotionGuidedRelocationStrategy, "accumulate_2d", "накопление градиентов"),
                                   (M.MotionGuidedRelocationStrategy, "accumulate_time", "накопление градиентов"),
                                   (Trainer, "_evaluate_psnr_subset", "проверка PSNR"),
                                   (Trainer, "_log_stats_to_tb", "запись TensorBoard"),
                                   (Trainer, "_write_viewer_snapshot", "запись снимка")):
            func = owner.__dict__[name]
            still = isinstance(func, staticmethod)
            timed = parts.wrap(title, func.__func__ if still else func)
            setattr(owner, name, staticmethod(timed) if still else timed)

    begin, note = time.perf_counter(), {}
    try:
        cli.main()
    except Stop:
        print(f"[замер] остановлено на шаге {STOP}", flush=True)
    note.update(wall_s=time.perf_counter() - begin, fast_data=FAST_DATA, fast_ssim=FAST_SSIM, late=bool(LATE), profile=PROFILE,
                allocated_gb=torch.cuda.max_memory_allocated() / 2**30, reserved_gb=torch.cuda.max_memory_reserved() / 2**30)
    from prep_run import own_peak_ram
    note["ram_gb"] = own_peak_ram()
    if len(marks) > 22:
        d = torch.tensor([b - a for a, b in zip(marks[20:], marks[21:])], dtype=torch.float64)
        note.update(steps=len(d), step_mean_s=float(d.mean()), step_median_s=float(d.median()))
        note["loss"] = [float(x) for x in torch.stack(losses).cpu()]
        note["sections_per_step_s"] = {k: v / len(d) for k, v in sorted(parts.sec.items(), key=lambda x: -x[1])}
    if frames:
        note.update(frames_asked=frames.asked, frames_read=frames.misses, frames_wait_s=frames.wait)
    print("[замер] " + json.dumps({k: v for k, v in note.items() if k != "loss"}, ensure_ascii=False), flush=True)
    if REPORT:
        Path(REPORT).write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
