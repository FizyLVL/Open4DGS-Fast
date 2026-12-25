"""Массивная геометрия подготовки точек Open4DGS.

Те же формулы, тот же float64, тот же порядок наблюдений и те же пороги, что в
prep-roma-trigs-memory.py, но без Python-цикла по каждой точке: системы DLT
группируются по числу камер и решаются пачками. Случаи, которых нет в этом
конвейере (sync/rolling shutter, аудит, debug), сюда не попадают: их
по-прежнему считает исходный код.
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CHUNK = 16384


class Observations:
    """Наблюдения точек плоскими массивами; снаружи ведёт себя как исходный список списков."""

    def __init__(self, start, cam, uv):
        self.start, self.cam, self.uv = start, cam, uv      # uv: float64, наружу float32

    def __len__(self):
        return len(self.start) - 1

    def __getitem__(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        a, b = self.start[i], self.start[i + 1]
        return [(int(c), u.astype(np.float32)) for c, u in zip(self.cam[a:b], self.uv[a:b])]

    def point(self):
        return np.repeat(np.arange(len(self)), np.diff(self.start))

    def take(self, keep):
        n = np.diff(self.start)
        rows = np.repeat(keep, n)
        return Observations(np.r_[0, np.cumsum(n[keep])], self.cam[rows], self.uv[rows])


def _row_mean(values, start):
    """np.mean каждой группы: по длинам групп, чтобы порядок сложения совпал с исходным."""
    n = np.diff(start)
    out = np.empty(len(n), np.float64)
    for m in np.unique(n):
        ix = np.flatnonzero(n == m)
        out[ix] = values[start[ix][:, None] + np.arange(m)].mean(axis=1) if m else 0.
    return out


def components(pair_matches, merge_px):
    """build_multiview_components + average_observations_per_camera. Порядок компонент,
    камер внутри компоненты и сложения совпадает с исходным."""
    cam, uv, flow = [], [], []
    for a, b, ka, kb, _, _, fa, fb in pair_matches:
        n = len(ka)
        cam.append(np.tile([a, b], n))
        uv.append(np.stack([ka, kb], 1).reshape(-1, 2).astype(np.float64))
        z = np.zeros(n)
        flow.append(np.stack([z if fa is None else fa, z if fb is None else fb], 1).reshape(-1).astype(np.float64))
    if not cam:
        return np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros((0, 2)), np.zeros(0)
    cam, uv, flow = np.concatenate(cam).astype(np.int64), np.concatenate(uv), np.concatenate(flow)
    n = len(cam)
    ea, eb = [np.arange(0, n, 2)], [np.arange(1, n, 2)]
    r2 = float(merge_px) ** 2
    for c in np.unique(cam):
        ids = np.flatnonzero(cam == c)
        if len(ids) < 2:
            continue
        p = uv[ids]
        e = cKDTree(p).query_pairs(float(merge_px), output_type="ndarray")
        if len(e):
            d = p[e[:, 0]] - p[e[:, 1]]
            e = e[d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] <= r2]
            ea.append(ids[e[:, 0]])
            eb.append(ids[e[:, 1]])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    count, label = connected_components(coo_matrix((np.ones(len(ea), bool), (ea, eb)), shape=(n, n)), directed=False)
    first = np.full(count, n)
    np.minimum.at(first, label, np.arange(n))
    rank = np.empty(count, np.int64)
    rank[np.argsort(first)] = np.arange(count)
    comp = rank[label]
    # группы (компонента, камера) в порядке первого появления камеры внутри компоненты
    ncam = int(cam.max()) + 1
    _, gfirst, ginv = np.unique(comp * ncam + cam, return_index=True, return_inverse=True)
    order = np.lexsort((gfirst, comp[gfirst]))
    pos = np.empty(len(order), np.int64)
    pos[order] = np.arange(len(order))
    g = pos[ginv.reshape(-1)]
    k = np.bincount(g)
    guv = np.stack([np.bincount(g, uv[:, i]) for i in (0, 1)], 1) / k[:, None]
    gflow = np.bincount(g, flow) / k
    if (k >= 8).any():                       # здесь np.mean складывает попарно, повторяем его буквально
        by = np.argsort(g, kind="stable")
        s = np.r_[0, np.cumsum(k)]
        for i in np.flatnonzero(k >= 8):
            rows = by[s[i]:s[i + 1]]
            guv[i] = np.mean(np.stack(list(uv[rows]), axis=0), axis=0)
            gflow[i] = float(np.mean([float(v) for v in flow[rows]]))
    gcomp = comp[gfirst][order]
    return np.r_[0, np.cumsum(np.bincount(gcomp, minlength=count))], cam[gfirst][order], guv, gflow


def solve(start, cam, uv, cameras, angles):
    """DLT, ошибка репроекции, глубина и угол для всех точек (в каждой не меньше двух камер)."""
    n = np.diff(start)
    xyz, good = np.zeros((len(n), 3)), np.zeros(len(n), bool)
    err, dep, deg = np.full(len(n), np.inf), np.zeros(len(n), bool), np.zeros(len(n))
    P = np.stack([c.extrinsic for c in cameras])
    R, T = np.stack([c.R for c in cameras]), np.stack([c.t for c in cameras])
    C = np.stack([c.center_world for c in cameras])
    ray = np.empty_like(uv)
    for c in np.unique(cam):
        ix = np.flatnonzero(cam == c)
        ray[ix] = cameras[c].unproject_image_points(uv[ix])
    zero = np.zeros((3, 1))
    for m in np.unique(n):
        every = np.flatnonzero(n == m)
        for at in range(0, len(every), max(1, CHUNK // int(m))):
            ix = every[at:at + max(1, CHUNK // int(m))]
            ob = start[ix][:, None] + np.arange(m)
            cc, pc = cam[ob], P[cam[ob]]
            rows = np.empty((len(ix), m, 2, 4))
            rows[:, :, 0] = ray[ob][:, :, 0, None] * pc[:, :, 2] - pc[:, :, 0]
            rows[:, :, 1] = ray[ob][:, :, 1, None] * pc[:, :, 2] - pc[:, :, 1]
            h = np.linalg.svd(rows.reshape(len(ix), 2 * m, 4), full_matrices=False)[2][:, -1]
            ok = np.abs(h[:, 3]) >= 1e-12
            with np.errstate(all="ignore"):
                x = h[:, :3] / h[:, 3:4]
            ok &= np.isfinite(x).all(1)
            x[~ok] = 0
            pcam = np.einsum("nmij,nj->nmi", R[cc], x) + T[cc]
            e = np.full((len(ix), m), np.inf)
            seen = pcam[..., 2] > 1e-9
            for c in np.unique(cc):
                w = seen & (cc == c)
                if w.any():
                    k = cameras[c]
                    f = cv2.fisheye.projectPoints if k.camera_model_name.upper() == "OPENCV_FISHEYE" else cv2.projectPoints
                    d = f(pcam[w][:, None], zero, zero, k._K, k._D)[0].reshape(-1, 2) - uv[ob[w]]
                    d = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1])
                    e[w] = np.where(np.isfinite(d), d, np.inf)
            xyz[ix], good[ix], err[ix], dep[ix] = x, ok, e.mean(1), (pcam[..., 2] > 0).all(1)
            if angles:
                r = x[:, None] - C[cc]
                ln = np.linalg.norm(r, axis=2)
                far = ln >= 1e-9
                r /= np.where(far, ln, 1.)[..., None]
                q = np.clip(r @ r.swapaxes(1, 2), -1., 1.)
                q[~far] = 1
                q.swapaxes(1, 2)[~far] = 1
                q[:, np.arange(m), np.arange(m)] = 1
                deg[ix] = np.degrees(np.arccos(q.min(axis=(1, 2))))
    return xyz, good, err, dep, deg


def _first_seen(cam, n):
    """Место каждой камеры в порядке первого появления: так её обходит словарь в исходнике."""
    u, i = np.unique(cam, return_index=True)
    rank = np.full(n, n, np.int64)
    rank[u[np.argsort(i)]] = np.arange(len(u))
    return rank


def _by_camera(point, cam, uv):
    return {int(c): (point[cam == c], uv[cam == c]) for c in np.unique(cam)}


def medoid_colors(P, obs, images):
    """_batch_compute_colors(mode='medoid')."""
    n, point = len(obs), obs.point()
    rgb = np.empty((len(point), 3), np.float32)
    for c in np.unique(obs.cam):
        ix = np.flatnonzero(obs.cam == c)
        rgb[ix] = P["bilinear_sample_rgb_batch"](images[c], obs.uv[ix].astype(np.float32))
    rgb = rgb[np.lexsort((_first_seen(obs.cam, len(images))[obs.cam], point))]
    out, k = np.zeros((n, 3), np.float32), np.diff(obs.start)
    for m in np.unique(k):
        ix = np.flatnonzero(k == m)
        c = rgb[obs.start[ix][:, None] + np.arange(m)]
        if m == 1:
            out[ix] = c[:, 0]
        elif m > 1:
            d = ((c - np.median(c, axis=1)[:, None]) ** 2).sum(2)
            out[ix] = c[np.arange(len(ix)), d.argmin(1)]
    return np.clip(out, 0., 1.).astype(np.float32)


def _bounds(P, xyz, meta, mult):
    if meta is None:
        return np.ones(len(xyz), bool)
    return np.array([P["within_scene_bounds"](x, meta, mult) for x in xyz], bool)


def _hist(n):
    u, i, c = np.unique(n, return_index=True, return_counts=True)
    return {str(int(u[j])): int(c[j]) for j in np.argsort(i)}


def fresh(P, *, pair_matches, merge_px, cameras, images, masks, use_masks, min_views, reproj_px, slack, slack_max,
          min_angle, meta, mult, fg_alpha, fg_fraction, core, radius, radius_factor, knn):
    """Компоненты -> точки -> фильтры -> цвета. Возвращает позиции, цвета, наблюдения и счётчики для debug."""
    start, cam, uv, flow = components(pair_matches, merge_px)
    n = np.diff(start)
    s = {"total": len(n), "support_hist": _hist(n)}
    enough = n >= max(int(min_views), 2)
    s["rej_min_views"] = int((n < min_views).sum())
    s["rej_triang"] = int(((n >= min_views) & (n < 2)).sum())
    allowed = reproj_px + np.minimum(slack * _row_mean(flow, start), slack_max)[enough]
    rows = np.repeat(enough, n)
    obs = Observations(np.r_[0, np.cumsum(n[enough])], cam[rows], uv[rows])
    xyz, good, err, front, deg = solve(obs.start, obs.cam, obs.uv, cameras, min_angle > 0)
    left = good.copy()
    s["rej_triang"] += int((~good).sum())
    for name, bad in (("rej_bounds", ~_bounds(P, xyz, meta, mult)), ("rej_depth", ~front),
                      ("rej_reproj", err > allowed), ("rej_angle", (deg < min_angle) & (min_angle > 0))):
        s[name] = int((left & bad).sum())
        left &= ~bad
    pos, obs = xyz[left].astype(np.float32), obs.take(left)
    s["hist_pre"] = _hist(np.diff(obs.start))
    s["rej_mask"] = 0
    if use_masks and len(pos):
        keep = P["batch_mask_filter_distorted"](pos, None, cameras, masks, fg_alpha, fg_fraction,
                                                overrides=_by_camera(obs.point(), obs.cam, obs.uv))
        s["rej_mask"] = int((~keep).sum())
        pos, obs = pos[keep], obs.take(keep)
    k = np.diff(obs.start)
    s["core"] = {"enabled": int(bool(core)), "trusted_three_plus": int((k >= 3).sum()),
                 "two_view_candidates": int((k == 2).sum()), "two_view_kept": int((k == 2).sum()),
                 "two_view_rejected": 0, "radii": [], "trusted_median_knn": [], "support_knn": int(knn)}
    if len(pos) and core:
        keep, c = P["filter_two_view_by_three_view_core"](
            [pos], k.astype(np.int32), enabled=True, radius=float(radius), radius_factor=float(radius_factor), support_knn=int(knn))
        pos, obs, s["core"] = pos[keep], obs.take(keep), c
        print(f"  [two-view-support:fresh] core={c['trusted_three_plus']:,} two_view={c['two_view_candidates']:,} "
              f"kept={c['two_view_kept']:,} rejected={c['two_view_rejected']:,} radius={c['radii']}")
    s["accepted"], s["hist"] = len(pos), _hist(np.diff(obs.start))
    return pos, medoid_colors(P, obs, images) if len(pos) else np.zeros((0, 3), np.float32), obs, s


def track(P, *, cloud, cameras, model, warps, min_cert, min_cert_fast, fast_px, delta, reproj_px, min_views, min_angle,
          core, radius, radius_factor, knn, meta, mult, masks, fg_alpha, fg_fraction, slack, slack_max):
    """track_points_to_next_keyframe для готовых потоков без sync и rolling shutter."""
    obs, s = cloud.observations, {"points_input": int(len(cloud.positions))}
    for k in ("no_warp", "low_certainty", "cycle", "min_views", "triangulation", "reprojection", "angle", "bounds", "mask"):
        s["rej_" + k] = 0
    s["accepted"] = 0
    point, rank = obs.point(), _first_seen(obs.cam, len(cameras))
    uv_a = obs.uv.astype(np.float32)
    uv_b, live, step = np.empty_like(uv_a), np.zeros(len(point), bool), max(abs(int(delta)), 1)
    checked = False
    for c in np.argsort(rank)[:len(np.unique(obs.cam))]:
        dense, ix = warps[c], np.flatnonzero(obs.cam == c)
        if not checked:
            if not P["validate_warp_layout"](model, dense):
                raise RuntimeError("dense-warp layout does not match the forward-warp convention")
            checked = True
        b, cert = model.sample_at_uvs(dense, uv_a[ix])
        inside = ~((b[:, 0] < 0) | (b[:, 0] > dense.w_b - 1) | (b[:, 1] < 0) | (b[:, 1] > dense.h_b - 1))
        d = b.astype(np.float64) - uv_a[ix].astype(np.float64)
        floor = np.full(len(ix), float(min_cert))
        if min_cert_fast > 0:
            floor[np.sqrt((d * d).sum(1)) / step >= fast_px] = min(float(min_cert), float(min_cert_fast))
        low = inside & (cert < floor)
        s["rej_low_certainty"] += int(low.sum())
        uv_b[ix], live[ix] = b, inside & ~low
    by = np.lexsort((rank[obs.cam], point))
    by = by[live[by]]
    n = np.bincount(point[by], minlength=len(obs))
    s["rej_no_warp"], s["rej_min_views"] = int((n == 0).sum()), int(((n > 0) & (n < min_views)).sum())
    by = by[n[point[by]] >= max(int(min_views), 2)]
    src, n = np.unique(point[by], return_counts=True)
    start, cam = np.r_[0, np.cumsum(n)], obs.cam[by]
    a, b = uv_a[by].astype(np.float64), uv_b[by].astype(np.float64)
    d = b - a
    allowed = reproj_px + np.minimum(slack * _row_mean(np.sqrt((d * d).sum(1)) / step, start), slack_max)
    x0, ok0, e0, f0, g0 = solve(start, cam, a, cameras, min_angle > 0)
    x1, ok1, e1, f1, g1 = solve(start, cam, b, cameras, min_angle > 0)
    left = np.ones(len(src), bool)
    for name, bad in (("triangulation", ~(ok0 & ok1)), ("bounds", ~(_bounds(P, x0, meta, mult) & _bounds(P, x1, meta, mult))),
                      ("reprojection", ~f0 | (e0 > allowed) | ~f1 | (e1 > allowed)),
                      ("angle", (np.minimum(g0, g1) < min_angle) & (min_angle > 0))):
        s["rej_" + name] += int((left & bad).sum())
        left &= ~bad
    s["accepted"] = int(left.sum())
    p0, p1, src, k = x0[left].astype(np.float32), x1[left].astype(np.float32), src[left].astype(np.int64), n[left].astype(np.int32)
    if len(p0) and masks is not None:
        rows = np.repeat(left, n)
        keep = P["batch_mask_filter_distorted"](p1, None, cameras, masks, fg_alpha, fg_fraction,
                                                overrides=_by_camera(np.repeat(np.arange(len(k)), k), cam[rows], b[rows]))
        s["rej_mask"] += int((~keep).sum())
        p0, p1, src, k = p0[keep], p1[keep], src[keep], k[keep]
    if len(p0):
        keep, c = P["filter_two_view_by_three_view_core"](
            [p0, p1], k, enabled=bool(core), radius=float(radius), radius_factor=float(radius_factor), support_knn=int(knn))
        if core:
            p0, p1, src = p0[keep], p1[keep], src[keep]
            print(f"  [two-view-support:temporal] core={c['trusted_three_plus']:,} two_view={c['two_view_candidates']:,} "
                  f"kept={c['two_view_kept']:,} rejected={c['two_view_rejected']:,} radii={c['radii']}")
    else:
        c = {"enabled": int(bool(core)), "trusted_three_plus": 0, "two_view_candidates": 0, "two_view_kept": 0,
             "two_view_rejected": 0, "radii": [], "trusted_median_knn": [], "support_knn": int(knn)}
    s["two_view_core_filter"], s["accepted"] = c, int(len(p0))
    return p0, p1, cloud.colors[src].astype(np.float32, copy=False), src, s
