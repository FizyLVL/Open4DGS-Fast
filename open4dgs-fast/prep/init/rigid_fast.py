"""rigid_cluster_motion на нескольких процессах с тем же результатом.

Опорные кадры независимы, общий у них только генератор случайных троек RANSAC. Поэтому:
1) процессы находят, какие подгонки состоятся и сколько в каждой точек;
2) главный процесс вытягивает тройки из одного генератора в исходном порядке;
3) процессы выполняют исходную функцию по одному кадру, получая готовые тройки.
"""
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.spatial import cKDTree

import rigid_motion as R

NAMES = ("positions", "colors", "velocities", "accelerations", "has_acceleration", "track_flags", "source_frames", "is_static")


class Replay:
    """Вместо rng: выдаёт вытянутые заранее тройки и проверяет, что просят именно их."""

    def __init__(self, draws, per):
        self.draws, self.per, self.at = draws, per, 0

    def choice(self, n, k, replace=False):
        size, rows = self.draws[self.at // self.per]
        if (n, k) != (size, 3):
            raise RuntimeError(f"rigid_fast: ждали выборку из {size}, запрошена из {n}")
        row = rows[self.at % self.per]
        self.at += 1
        return row


def _load(path, k, delta):
    a = {n: np.load(os.path.join(path, n + ".npy"), mmap_mode="r") for n in NAMES}
    rows = np.flatnonzero(np.isin(np.asarray(a["source_frames"]), (k - delta, k, k + delta)))
    return rows, {n: np.asarray(v[rows]) for n, v in a.items()}


def plan(path, k, delta, p):
    """Размеры выборок RANSAC кадра k в том порядке, в каком их запросит исходная функция."""
    _, a = _load(path, k, delta)
    sf, pos = a["source_frames"], a["positions"].astype(np.float64)
    me = (sf == k) & ~a["is_static"].astype(bool)
    x = pos[me]
    if len(x) < p.min_cluster_points:
        return []
    spacing = R.median_spacing(x, seed=p.seed)
    if spacing <= 0:
        return []
    size, d = p.cluster_size if p.cluster_size > 0 else p.cluster_size_spacings * spacing, float(delta)
    vel, acc, flags = a["velocities"][me].astype(np.float64), a["accelerations"][me].astype(np.float64), a["track_flags"][me]
    _, cid = np.unique(np.floor(x / size).astype(np.int64), axis=0, return_inverse=True)
    cid, need, found = cid.reshape(-1), max(3, p.min_tracks), []
    for sign, bit in ((1, R.TRACK_FWD), (-1, R.TRACK_BWD)):
        near = pos[sf == k + sign * delta]
        if len(near) == 0:
            continue
        e = x + d * vel + 0.5 * acc * d * d if sign > 0 else x - d * vel + 0.5 * acc * d * d
        have = (flags & bit) > 0
        gate = have & (cKDTree(near).query(e)[0] < p.gate_spacings * spacing)
        move = gate & (np.linalg.norm(e - x, axis=1) >= p.min_motion_spacings * spacing)
        n_have, n_gate, n_move = (np.bincount(cid, w).astype(np.int64) for w in (have, gate, move))
        found.append(np.where((n_have >= p.min_tracks) & (n_move >= p.min_tracks) & (n_gate >= need), n_gate, 0))
    big = np.bincount(cid) >= p.min_cluster_points
    return [int(n) for c in np.flatnonzero(big) for n in (f[c] for f in found) if n]


def fit(path, k, delta, p, draws):
    rows, a = _load(path, k, delta)
    rng = Replay(draws, int(p.ransac_iters))
    vel, acc, has, flags, changed, stats = R.rigid_cluster_motion(**a, frame_delta=delta, params=p, only=(k,), rng=rng)
    if rng.at != len(draws) * rng.per:
        raise RuntimeError("rigid_fast: число подгонок не совпало с планом")
    return rows[changed], vel[changed], acc[changed], has[changed], flags[changed], stats


def workers():
    return int(os.environ.get("PREP_WORKERS", 0)) or max(1, min(8, (os.cpu_count() or 2) - 2))


def rigid_cluster_motion(*, frame_delta, params, **arrays):
    start, n = time.time(), workers()
    frames = [int(k) for k in np.unique(arrays["source_frames"])]
    if n < 2 or len(frames) < 2:
        return R.rigid_cluster_motion(**arrays, frame_delta=frame_delta, params=params)
    folder = tempfile.mkdtemp(prefix="rigid-")
    old = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    os.environ.update({k: "1" for k in old})        # наследуют только процессы
    try:
        for name in NAMES:
            np.save(os.path.join(folder, name + ".npy"), np.asarray(arrays[name]))
        rng, per, stats = np.random.default_rng(params.seed), int(params.ransac_iters), R.RigidMotionStats()
        vel = np.array(arrays["velocities"], np.float64).astype(np.float32)
        acc = np.array(arrays["accelerations"], np.float64).astype(np.float32)
        has, flags = np.array(arrays["has_acceleration"], bool), np.array(arrays["track_flags"], np.uint8)
        changed = np.zeros(len(vel), bool)
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            sizes = [pool.submit(plan, folder, k, frame_delta, params) for k in frames]
            jobs = []
            for k, s in zip(frames, sizes):
                draws = [(m, np.stack([rng.choice(m, 3, replace=False) for _ in range(per)])) for m in s.result()]
                jobs.append(pool.submit(fit, folder, k, frame_delta, params, draws))
            for j in jobs:
                rows, v, a, h, f, one = j.result()
                vel[rows], acc[rows], has[rows], flags[rows], changed[rows] = v, a, h, f, True
                for name, value in vars(one).items():
                    if isinstance(value, dict):
                        for side in value:
                            getattr(stats, name)[side] += value[side]
                    else:
                        setattr(stats, name, getattr(stats, name) + value)
        stats.rows_changed = int(changed.sum())
        print(f"[rigid-fast] процессов {n}, {time.time() - start:.0f} с", flush=True)
        return vel, acc, has, flags, changed, stats
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        shutil.rmtree(folder, ignore_errors=True)
