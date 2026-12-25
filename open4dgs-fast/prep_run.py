"""Подготовка точек: быстрый вариант (по умолчанию) или эталон с тем же секундомером (--core ...).

Нейросети, веса, точность, разрешение и порядок случайных чисел те же, что у prep_fast.py.
Быстрый вариант не повторяет одинаковую работу:
- признаки кадра для RoMa считаются один раз, а не в каждой паре камер;
- признаки кадра для MEMFOF берутся из соседней тройки кадров;
- неиспользуемый прямой поток t -> t+-2 не считается;
- геометрия точек решается пачками (geom_fast), подгонки кластеров идут в процессах (rigid_fast).
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def own_peak_ram():
    """Пик ОЗУ этого процесса, ГБ: python.exe из .venv только запускает настоящий, снаружи его не видно."""
    if os.name != "nt":
        return None
    import ctypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (n, ctypes.c_size_t) for n in ("peak", "ws", "q1", "q2", "q3", "q4", "pagefile", "peak_pagefile")]
    c = Counters(cb=ctypes.sizeof(Counters))
    get = ctypes.windll.kernel32.K32GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    return c.peak / 2**30 if get(ctypes.c_void_p(-1), ctypes.byref(c), c.cb) else None


class Clock:
    """Время по этапам: вложенные вызовы вычитаются, чтобы сумма сошлась."""

    def __init__(self):
        self.total, self.calls, self.stack, self.begin = {}, {}, [], time.perf_counter()

    def wrap(self, name, func):
        def inner(*a, **k):
            t = time.perf_counter()
            self.stack.append(0.)
            try:
                return func(*a, **k)
            finally:
                full = time.perf_counter() - t
                own = full - self.stack.pop()
                if self.stack:
                    self.stack[-1] += full
                self.total[name] = self.total.get(name, 0.) + own
                self.calls[name] = self.calls.get(name, 0) + 1
        return inner


def share_roma_features(backend, torch, F, limit):
    """RoMaV2.match для режима fast, где признаки кадра берутся из памяти."""
    import romav2.romav2 as rv
    from collections import OrderedDict
    model, seen, stats = backend._model, OrderedDict(), {"new": 0, "reused": 0}
    if model.H_hr is not None or model.bidirectional:
        return stats
    raw_f, raw_fine = model.f, model.refiner_features

    def image(path):
        key = str(path)
        if key not in seen:
            lr = F.interpolate(model._load_image(path), size=(model.H_lr, model.W_lr), mode="bicubic",
                               align_corners=False, antialias=True)
            seen[key] = {"lr": lr, "f": raw_f(lr), "fine": raw_fine(lr)}
            stats["new"] += 1
        else:
            seen.move_to_end(key)
            stats["reused"] += 1
        while len(seen) > 2 and (len(seen) > limit or torch.cuda.is_available()
                                 and torch.cuda.memory_allocated() > 0.55 * torch.cuda.get_device_properties(0).total_memory):
            seen.popitem(last=False)
            stats["dropped"] = stats.get("dropped", 0) + 1
        return seen[key]

    class Take(torch.nn.Module):
        """Отдаёт готовые признаки того кадра, чей тензор передал forward."""

        def __init__(self, name):
            super().__init__()
            self.name = name

        def forward(self, lr):
            hit = next(v for v in (a, b) if v["lr"] is lr)[self.name]
            return list(hit) if isinstance(hit, list) else dict(hit)   # список внутри модели меняется

    a = b = None

    def match(path_a, path_b):
        try:
            return once(path_a, path_b)
        except torch.cuda.OutOfMemoryError:       # иначе исходный код молча пропустил бы пару камер
            stats["out_of_memory"] = stats.get("out_of_memory", 0) + 1
            seen.clear()
        torch.cuda.empty_cache()
        return once(path_a, path_b)

    @torch.inference_mode()
    def once(path_a, path_b):
        nonlocal a, b
        model.eval()
        a = image(path_a)
        b = image(path_b)
        p = model(a["lr"], b["lr"], img_A_hr=None, img_B_hr=None)
        if Path(path_a).parent == Path(path_b).parent:      # сдвиг t -> t+2: кадр t больше не понадобится
            seen.pop(str(path_a), None)
        overlap, precision = rv._map_confidence(confidence=p["confidence_AB"], threshold=model.threshold)
        return {"warp_AB": p["warp_AB"].clone(), "confidence_AB": p["confidence_AB"].clone(),
                "overlap_AB": overlap.clone(), "precision_AB": precision.clone(),
                "warp_BA": None, "confidence_BA": None, "overlap_BA": None, "precision_BA": None}

    model.f, model.refiner_features = Take("f"), Take("fine")
    model.match = match
    return stats


def share_memfof(RB, torch, keep):
    """Повторы троек (как в prep_fast.py) плюс повторное использование признаков отдельных кадров."""
    import hashlib
    from collections import OrderedDict
    from contextlib import nullcontext
    import numpy as np
    flows, maps = OrderedDict(), OrderedDict()
    stats = {"done": 0, "reused": 0, "features_reused": 0, "half": None, "gap_px": None}
    original_triplet_flows = RB.MemfofTemporalBackend.triplet_flows

    def oversized(self, images):
        return max(images[1].shape[:2]) > self.max_side

    def digest(im):
        return hashlib.blake2b(np.ascontiguousarray(im).data, digest_size=16, key=str(im.shape).encode()[:64]).digest()

    def compute(self, images, keys, half, cached=True):
        H, W = images[1].shape[:2]
        if max(H, W) > self.max_side:
            raise RuntimeError("кадр больше max_side: этот размер считает prep_fast.py")
        hp, wp = (H + 31) // 32 * 32, (W + 31) // 32 * 32
        stack = np.zeros((3, hp, wp, 3), np.float32)
        for i, im in enumerate(images):
            stack[i, :H, :W] = im
            stack[i, H:, :W] = im[-1:]
            stack[i, :, W:] = stack[i, :, W - 1:W]
        inp = torch.from_numpy(stack).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
        have = [maps.get((k, half)) if cached else None for k in keys]
        stats["features_reused"] += sum(h is not None for h in have)
        with torch.autocast("cuda", dtype=torch.float16) if half else nullcontext(), torch.inference_mode():
            out = self._model(inp, fmap_cache=have)
            bwd, fwd = out["flow"][-1].unbind(dim=1)
        if cached:
            for k, m in zip(keys, out["fmap_cache"]):
                maps[(k, half)] = m
                maps.move_to_end((k, half))
            while len(maps) > keep:
                maps.popitem(last=False)
        return [x[0, :, :H, :W].float().cpu().numpy().astype(np.float16) for x in (bwd, fwd)] + [1.0]

    def triplet_flows(self, *images):
        if oversized(self, images):
            # Preserve the original backend's resize and flow scale.
            return original_triplet_flows(self, *images)
        keys = [digest(im) for im in images]
        key = tuple(keys)
        if key in flows:
            flows.move_to_end(key)
            stats["reused"] += 1
            return flows[key]
        choose_precision(self, *images)
        out = compute(self, images, keys, stats["half"])
        if stats["half"] and not (np.isfinite(out[0]).all() and np.isfinite(out[1]).all()):
            out = compute(self, images, keys, False)
        flows[key] = tuple(out)
        while len(flows) > keep:
            flows.popitem(last=False)
        stats["done"] += 1
        return flows[key]

    def choose_precision(self, *images):
        if stats["half"] is None and not oversized(self, images):
            keys = [None] * 3
            full, fast = compute(self, images, keys, False, False), compute(self, images, keys, True, False)
            gap = max(float(np.percentile(np.abs(p.astype(np.float32) - q.astype(np.float32)), 99)) for p, q in zip(full[:2], fast[:2]))
            stats.update(half=bool(np.isfinite(gap) and gap < .1), gap_px=gap)
            print(f"[движение] половинная точность: расхождение {gap:.3f} px, {'да' if stats['half'] else 'нет'}", flush=True)

    RB.MemfofTemporalBackend.triplet_flows = triplet_flows
    RB.MemfofTemporalBackend.choose_precision = choose_precision
    return stats


def main():
    import importlib.util
    core = HERE / "prep"
    base = "--core" in sys.argv
    if base:
        i = sys.argv.index("--core")
        core = Path(sys.argv[i + 1]).resolve()
        del sys.argv[i:i + 2]
    report = None
    if "--timing" in sys.argv:
        i = sys.argv.index("--timing")
        report = Path(sys.argv[i + 1]).resolve()
        del sys.argv[i:i + 2]
    import torch
    import torch.nn.functional as F
    clock, shared, keep = Clock(), {}, int(os.environ.get("PREP_CAMERAS", 30)) * 12
    if base:
        sys.path.insert(0, str(ROOT))
        import prep_fast as reference             # ставит свои ускорения эталона, запускаем с секундомером
        if Path(reference.CORE).resolve() != (core / "init").resolve():
            raise SystemExit("эталон ожидает open4dgs-core/prep")
        import roma_backends as RB
        shared["memfof"] = reference.stats
    else:
        sys.path.insert(0, str(core / "init"))
        import roma_backends as RB
        shared["memfof"] = share_memfof(RB, torch, keep)
        make = RB.create_roma_backend

        def create(**k):
            b = make(**k)
            if k.get("backend") == "v2":
                shared["roma"] = share_roma_features(b, torch, F, int(os.environ.get("ROMA_CACHE", 32)))
            return b
        RB.create_roma_backend = create
    script = core / "init" / "prep-roma-trigs-memory.py"
    spec = importlib.util.spec_from_file_location("open4dgs_prep", script)
    prep = importlib.util.module_from_spec(spec)
    sys.modules["open4dgs_prep"] = prep
    sys.argv[0] = str(script)
    spec.loader.exec_module(prep)
    names = {"create_roma_backend": "загрузка моделей", "MemfofTemporalBackend": "загрузка моделей",
             "load_frame_images": "чтение кадров", "load_frame_masks": "чтение масок", "frame_input_fingerprint": "контрольные суммы",
             "run_roma_pair": "пары камер (RoMa)", "build_roma_warp": "сдвиг кадра (RoMa)",
             "pair_ransac_with_motion_slack": "RANSAC пар", "reconstruct_frame_cloud": "геометрия: точки",
             "track_points_to_next_keyframe": "геометрия: трекинг", "_append_assembled_frame": "сборка кадра",
             "accelerations_for_rows": "сборка кадра", "track_flags_for_rows": "сборка кадра",
             "apply_rigid_cluster_motion": "подгонка кластеров", "apply_motion_budget": "отбор точек",
             "_atomic_savez": "запись npz"}
    RB.MemfofTemporalBackend.triplet_flows = clock.wrap("поток (MEMFOF)", RB.MemfofTemporalBackend.triplet_flows)
    for name, title in names.items():
        if name == "MemfofTemporalBackend":
            RB.MemfofTemporalBackend.__init__ = clock.wrap(title, RB.MemfofTemporalBackend.__init__)
        else:
            setattr(prep, name, clock.wrap(title, getattr(prep, name)))
    clock.wrap("прочее", prep.main)()
    wall = time.perf_counter() - clock.begin
    rows = sorted(clock.total.items(), key=lambda x: -x[1])
    for name, sec in rows:
        print(f"[время] {name}: {sec:.1f} с, вызовов {clock.calls[name]}", flush=True)
    vram = {}
    if torch.cuda.is_available():
        vram = {"allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "reserved_gb": torch.cuda.max_memory_reserved() / 2**30}
    vram["ram_gb"] = own_peak_ram()
    print(f"[время] всего {wall:.1f} с; видеопамять {vram}; повторное использование {shared}", flush=True)
    if report:
        report.write_text(json.dumps({"variant": "эталон" if base else "быстрый", "wall_s": wall, "stages_s": dict(rows),
                                      "calls": clock.calls, "vram": vram, "shared": shared}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
