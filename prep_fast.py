"""Ускоренная подготовка точек: запускает штатный скрипт Open4DGS, но
1) не считает одно и то же движение дважды для соседних опорных кадров;
2) считает MEMFOF в половинной точности, если проверка на первом кадре это разрешила;
3) показывает прогресс там, где штатный скрипт молчит."""
import hashlib
import os
import runpy
import sys
import time
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

CORE = Path(__file__).resolve().parent / "open4dgs-core" / "prep" / "init"
sys.path.insert(0, str(CORE))
import roma_backends

original = roma_backends.MemfofTemporalBackend.triplet_flows
cache, keep = OrderedDict(), int(os.environ.get("PREP_CAMERAS", 21)) * 12
stats = {"done": 0, "reused": 0, "half": None, "shown": 0.0}


def digest(images):
    h = hashlib.blake2b(digest_size=16)
    for image in images:
        h.update(str(image.shape).encode())
        h.update(np.ascontiguousarray(image).data)
    return h.digest()


def compute(self, images, half):
    cuda = str(self.device).startswith("cuda")
    with torch.autocast("cuda", dtype=torch.float16) if half and cuda else nullcontext():
        return original(self, *images)


def triplet_flows(self, prev, now, following):
    images = (prev, now, following)
    key = digest(images)
    if key in cache:
        cache.move_to_end(key)
        stats["reused"] += 1
    else:
        if stats["half"] is None:
            full = compute(self, images, False)
            stats["half"] = False
            if str(self.device).startswith("cuda"):
                try:
                    fast = compute(self, images, True)
                    gap = max(float(np.percentile(np.abs(a.astype(np.float32) - b.astype(np.float32)), 99))
                              for a, b in zip(full[:2], fast[:2]))
                    stats["half"] = bool(np.isfinite(gap) and gap < .1)
                    print(f"[ускорение] половинная точность: расхождение {gap:.3f} px, "
                          f"{'включаю' if stats['half'] else 'оставляю полную'}", file=sys.stderr, flush=True)
                except RuntimeError as exc:
                    print(f"[ускорение] половинная точность не подошла: {exc}", file=sys.stderr, flush=True)
            result = full
        else:
            result = compute(self, images, stats["half"])
            if stats["half"] and not (np.isfinite(result[0]).all() and np.isfinite(result[1]).all()):
                result = compute(self, images, False)
        cache[key] = result
        while len(cache) > keep:
            cache.popitem(last=False)
        stats["done"] += 1
    if time.time() - stats["shown"] > 5:
        stats["shown"] = time.time()
        print(f"[движение] посчитано {stats['done']}, повторно взято {stats['reused']}", file=sys.stderr, flush=True)
    return result if key not in cache else cache[key]


roma_backends.MemfofTemporalBackend.triplet_flows = triplet_flows
if __name__ == "__main__":
    script = CORE / "prep-roma-trigs-memory.py"
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
    print(f"[движение] всего посчитано {stats['done']}, повторно взято {stats['reused']}", flush=True)
