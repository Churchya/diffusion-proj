"""Motion-compensated visible-background atlas for a short offline shot.

This is an optional postprocessor, not a new diffusion model. The archived
protocol passes its observed input, estimated object masks and an existing
video prediction. Only unmasked observations can populate the atlas.
The prediction serves as a fallback and, outside the mask, an effect veto.
No clip ID, test split or clean reference is used at inference.

Related ideas: scene templates (Lao et al., ICCV 2021) and homography-based
propagation (Ding et al., CVPR 2025). This implementation is an independent
CPU experiment, not a reproduction of either paper.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.sparse.linalg import spsolve

from aligned_background import _basis, _coords, _sample
from visible_background import _phase, _translation


def _pyramid(frame, bad):
    """Normalized convolution ensures masked RGB cannot affect registration."""
    gray = frame.astype(np.float32).mean(-1)
    levels = []
    visible = ~bad
    for sigma in (2.8, 1.25, 0.7):
        available = gaussian_filter(visible.astype(np.float32), sigma)
        val = gaussian_filter(gray * visible, sigma) / np.maximum(available, 1e-6)
        gy, gx = np.gradient(val)
        power = gy**2 + gx**2
        cutoff = max(.6, np.quantile(power[visible], .65)) if visible.any() else 1
        y, x = np.where((power >= cutoff) & visible)
        take = np.linspace(0, len(y) - 1, min(len(y), 2304), dtype=int)
        y, x = y[take], x[take]
        levels.append((np.stack([val, gy, gx], -1), y, x, _basis(y, x, bad.shape)))
    return levels


def _fit(anchor, source, bad, seed):
    """Robust affine registration on visible texture, coarse to fine."""
    reg = np.diag([1, 10, 10, 1, 10, 10]).astype(np.float32)
    m = seed.copy().astype(np.float32)
    for (f, y, x, q), (g, *_) in zip(anchor, source):
        for _ in range(8):
            j, uy, ux = _coords(y, x, q, m, bad)
            if len(j) < 100:
                return None, 0
            val, gy, gx = _sample(g, uy, ux).T
            err = f[y[j], x[j], 0] - val
            jac = np.column_stack([q[j] * gy[:, None], q[j] * gx[:, None]])
            w = jac.T * (1 / (1 + (err / 9)**2))
            update = np.linalg.solve(w @ jac + reg, w @ err).reshape(2, 3).T
            m += update
            if np.max(np.abs(update)) < .025:
                break
    if not np.isfinite(m).all():
        return None, 0
    score = (np.mean(np.abs(err) < 9) + np.mean(np.abs(err) < 4)) / 2
    return m, score


def _as_h(m, shape):
    """Centered displacement coefficients to a (row, column, 1) affine map."""
    h, w = shape
    return np.array([
        [1 + m[1, 0] / h, m[2, 0] / w, m[0, 0] - .5 * m[1:, 0].sum()],
        [m[1, 1] / h, 1 + m[2, 1] / w, m[0, 1] - .5 * m[1:, 1].sum()],
        [0, 0, 1],
    ])


class _Grid:
    """Bilinear residual motion with a first-difference regularizer."""

    def __init__(self, h, w):
        self.step = max(16, round(min(h, w) / 10))
        n, m = h // self.step + 2, w // self.step + 2
        self.shape = (n, m)
        self.size = n * m
        nodes = np.arange(self.size).reshape(n, m)
        left = np.r_[nodes[:-1].ravel(), nodes[:, :-1].ravel()]
        right = np.r_[nodes[1:].ravel(), nodes[:, 1:].ravel()]
        eye = sparse.eye(self.size, format="csr")
        diff = eye[left] - eye[right]
        reg = 15 * (diff.T @ diff) + .6 * eye
        self.reg = sparse.block_diag([reg, reg], format="csc")

    def _weights(self, y, x):
        n, m = self.shape
        u = np.clip(y / self.step, 0, n - 1.000001)
        v = np.clip(x / self.step, 0, m - 1.000001)
        a, b = u.astype(int), v.astype(int)
        f, g = u - a, v - b
        ids = (a * m + b)[:, None] + np.array([0, 1, m, m + 1])
        wt = np.column_stack(((1-f)*(1-g), (1-f)*g, f*(1-g), f*g))
        return ids, wt

    def evaluate(self, field, pts):
        if field is None:
            return 0
        ids, wt = self._weights(pts[0], pts[1])
        return np.sum(field[:, ids] * wt[None], axis=2)

    def align(self, anchor, source, bad, mat):
        """Retain a grid correction only if it generalizes to visible sites.

        Every fifth feature at each scale is omitted from that scale's
        residual-grid update. The affine seed uses all visible features.
        This is an in-video reliability check, not independent validation.
        """
        shift = np.zeros((2, self.size))
        for (f, y, x, _), (g, *_) in zip(anchor, source):
            if len(y) < 150:
                return None, 0
            pos = (mat @ np.stack([y, x, np.ones(len(y))]))[:2]
            test = np.arange(len(y)) % 5 == 0
            ids, wt = self._weights(y, x)

            def compare(field):
                u, v = pos + np.sum(field[:, ids] * wt[None], axis=2)
                jj = np.flatnonzero((u >= 0) & (v >= 0) &
                                    (u < bad.shape[0]-1) & (v < bad.shape[1]-1))
                iy, ix = u[jj].astype(int), v[jj].astype(int)
                jj = jj[~(bad[iy, ix] | bad[iy+1, ix] | bad[iy, ix+1] | bad[iy+1, ix+1])]
                val, gy, gx = _sample(g, u[jj], v[jj]).T
                return jj, f[y[jj], x[jj], 0] - val, gy, gx

            for _ in range(4):
                jj, err, gy, gx = compare(shift)
                good = ~test[jj]
                j = jj[good]
                if j.size < 100:
                    return None, 0
                vals = np.hstack((wt[j] * gy[good, None], wt[j] * gx[good, None]))
                cols = np.hstack((ids[j], ids[j] + self.size))
                jac = sparse.csr_matrix(
                    (vals.ravel(), cols.ravel(), 8 * np.arange(len(j)+1)),
                    shape=(len(j), 2 * self.size),
                )
                e = err[good]
                weight = 1 / (1 + (e / 10)**2)
                weighted = jac.T.multiply(weight[None]).tocsc()
                update = spsolve(weighted @ jac + self.reg,
                                 weighted @ e - self.reg @ shift.ravel())
                shift += update.reshape(2, -1)
                if not np.isfinite(shift).all() or np.max(np.abs(shift)) > 10:
                    return None, 0
                if np.max(np.abs(update)) < .04:
                    break
        if np.max(np.abs(shift)) < .25:
            return None, 0
        j0, e0, *_ = compare(np.zeros_like(shift))
        j1, e1, *_ = compare(shift)
        j, i0, i1 = np.intersect1d(j0, j1, assume_unique=True, return_indices=True)
        val = test[j]
        if val.sum() < 40:
            return None, 0
        before = np.minimum(np.abs(e0[i0[val]]), 20).mean()
        abs_after = np.abs(e1[i1[val]])
        after = np.minimum(abs_after, 20).mean()
        if before - after < max(.45, .12 * before):
            return None, 0
        return shift, ((abs_after < 9).mean() + (abs_after < 4).mean()) / 2


def _pose(frames, bad):
    """Map the middle frame directly to each other frame, avoiding drift."""
    n, h, w = bad.shape
    pivot = n // 2
    anchor = _pyramid(frames[pivot], bad[pivot])
    m = np.zeros((n, 3, 2), np.float32)
    quality = np.zeros(n)
    quality[pivot] = 1
    fields = [None] * n
    grid = _Grid(h, w)
    for sign in (-1, 1):
        for t in range(pivot + sign, n if sign == 1 else -1, sign):
            dst = _pyramid(frames[t], bad[t])
            pred = m[t-sign].copy()
            if abs(t - pivot) >= 2 and min(quality[t-sign], quality[t-2*sign]) > .5:
                pred += m[t-sign] - m[t-2*sign]
            fit, score = _fit(anchor, dst, bad[t], pred)
            if score < .5:
                dyx = _translation(_phase(frames[pivot], bad[pivot]),
                                   _phase(frames[t], bad[t]), (h, w))
                alt = np.zeros_like(pred)
                if dyx is not None:
                    alt[0] = dyx
                try2, score2 = _fit(anchor, dst, bad[t], alt)
                if score2 > score:
                    fit, score = try2, score2
            if (fit is None or score <= .35 or
                    np.max(np.abs(fit[1:] / np.array([[h], [w]]))) >= .6 or
                    not .4 < np.linalg.det(_as_h(fit, (h, w))) < 2.5):
                m[t] = m[t-sign]
                continue
            # Snap a true integer camera translation to prevent needless blur.
            if (np.max(np.abs(fit[0] - np.rint(fit[0]))) < .02 and
                    np.max(np.abs(fit[1:])) < .02):
                fit[0] = np.rint(fit[0])
                fit[1:] = 0
            m[t], quality[t] = fit, score
            if score < .94:
                fields[t], local = grid.align(anchor, dst, bad[t], _as_h(fit, (h, w)))
                quality[t] = max(local, score)
    return np.array([_as_h(x, (h, w)) for x in m]), quality, fields, grid


def _untrusted_donors(frames, masked, old):
    """Estimate an effect veto from the correction on visible source pixels.

    If the whole picture changed, do not interpret the difference as a local
    shadow. Erode support near the object to avoid copied mask-edge artifacts.
    """
    bad = maximum_filter(masked, size=(1, 5, 5))
    for t, mask in enumerate(bad):
        if mask.all():
            continue
        diff = old[t].astype(np.float32) - frames[t]
        if np.median(np.abs(diff[~mask])) > 6:
            continue
        v = uniform_filter((~mask).astype(np.float32), 5)
        local = uniform_filter(np.where(mask, 0, diff.mean(-1)), 5) / np.maximum(v, .1)
        veto = (np.abs(local) > 12) & (v > .20)
        bad[t] = mask | maximum_filter(veto, 3)
    return bad


def _atlas_coords(poses, use, edit, fields, model, scale=2):
    """Rasterize only the texels queried by an edit, at twice pixel density."""
    queries = {}
    for t in use:
        y, x = np.where(edit[t])
        if not y.size:
            continue
        inv = np.linalg.inv(poses[t])
        target = np.stack((y, x, np.ones_like(y)))
        p = inv @ target
        if fields[t] is not None:
            # Solve target = pose @ canonical + residual(canonical).
            initial = p[:2].copy()
            for _ in range(4):
                p[:2] = initial - inv[:2, :2] @ model.evaluate(fields[t], p)
            check = (poses[t] @ p)[:2] + model.evaluate(fields[t], p) - target[:2]
            keep = np.max(np.abs(check), axis=0) < .05
            p = p[:, keep]
            y, x = y[keep], x[keep]
        if y.size:
            queries[t] = (y, x, p[:2] * scale)
    if not queries:
        return None
    origin = np.floor(np.min([a[2].min(1) for a in queries.values()], axis=0)).astype(int)
    upper = np.floor(np.max([a[2].max(1) for a in queries.values()], axis=0)).astype(int)
    grid = np.zeros(upper - origin + 2, bool)
    for _, _, uv in queries.values():
        uv -= origin[:, None]
        i, j = uv.astype(np.int32)
        grid[i, j] = grid[i+1, j] = grid[i, j+1] = grid[i+1, j+1] = True
    i, j = np.where(grid)
    pts = np.stack(((origin[0] + i)/scale, (origin[1] + j)/scale, np.ones(i.size)))
    return queries, grid, pts


def _visible(frame, bad, mat, pts, field, model):
    """Reject interpolation across any blocked donor or frame boundary."""
    h, w = bad.shape
    y, x = (mat @ pts)[:2] + model.evaluate(field, pts)
    idx = np.flatnonzero((y >= 0) & (x >= 0) & (y < h-1) & (x < w-1))
    a, b = y[idx].astype(int), x[idx].astype(int)
    ok = ~(bad[a, b] | bad[a+1, b] | bad[a, b+1] | bad[a+1, b+1])
    ids = idx[ok]
    return ids, _sample(frame, y[ids], x[ids])


def _appearance(rgb):
    """Robust RGB estimate and confidence for each canonical location.

    Start near the median brightness. When the bright tail is well separated,
    prefer the brighter mode to limit propagation of transient dark shadows.
    Weight full RGB observations by a robust kernel about the selected sample.
    """
    good = rgb[:, :, 0] >= 0
    n = good.sum(axis=1)
    luma = rgb.mean(-1)
    order = np.argsort(np.where(good, luma, 1000), axis=1)
    ids = np.arange(len(n))

    def pick(q):
        rank = np.maximum(0, np.rint((n-1) * q).astype(int))
        return rgb[ids, order[ids, rank]]

    mid, high = pick(.5), pick(.84)
    shadow = high.mean(1) - mid.mean(1) > np.maximum(12, .13 * high.mean(1))
    ref = np.where(shadow[:, None], high, mid)
    diff = np.abs(rgb - ref[:, None, :]).mean(-1)
    weights = np.where(good, 1 / (1 + (diff / 8)**2)**2, 0)
    agree = weights.sum(1)
    color = np.sum(weights[:, :, None] * rgb, axis=1) / np.maximum(agree[:, None], 1e-6)
    fraction = agree / np.maximum(n, 1)
    need = max(1, min(3, rgb.shape[1] // 5))
    conf = np.clip((agree - 1) / need, 0, 1) * np.clip((fraction - .12) / .36, 0, 1)
    conf[n < 2] = 0
    return np.column_stack((color * conf[:, None], conf))


def _build(frames, bad, poses, use, grid, pts, fields, model):
    # Chunk by atlas point to avoid a full T x atlas-sized sample buffer.
    atlas = np.zeros((*grid.shape, 4), np.float32)
    out = np.empty((pts.shape[1], 4), np.float32)
    for start in range(0, len(out), 8192):
        chunk = pts[:, start:start+8192]
        rgb = np.full((chunk.shape[1], len(use), 3), -1, np.float32)
        for j, t in enumerate(use):
            idx, c = _visible(frames[t], bad[t], poses[t], chunk, fields[t], model)
            rgb[idx, j] = c
        out[start:start+len(rgb)] = _appearance(rgb)
    atlas[grid] = out
    return atlas


def _project(atlas, queries, edit, fallback):
    """Bilinearly interpolate premultiplied RGB; keep uncertain pixels."""
    out = fallback.copy()
    used = np.zeros_like(edit, bool)
    for t, (y, x, uv) in queries.items():
        obs = _sample(atlas, *uv)
        w = obs[:, -1:]
        col = obs[:, :3] / np.maximum(w, 1e-6)
        prior = fallback[t, y, x].astype(np.float32)
        blend = np.where(w >= .35, w, 0)
        out[t, y, x] = np.rint(prior + blend * (col - prior)).clip(0, 255).astype(np.uint8)
        used[t, y, x] = blend[:, 0] > 0
    return out, used


def recover(frames, masks, fallback, effects=None):
    """Return corrected video and Boolean map of donor-backed pixels.

    frames/fallback: matching uint8 T,H,W,3 videos. masks/effects: T,H,W,
    nonzero for removal or unreliable observations respectively. The method
    is bidirectional and assumes a single mostly static scene. No edits are
    permitted outside masks; unsupported observations retain fallback.
    """
    if (frames.ndim != 4 or frames.shape[-1] != 3 or fallback.shape != frames.shape or
            frames.dtype != np.uint8 or fallback.dtype != np.uint8):
        raise ValueError("expected matching uint8 T,H,W,3 videos")
    if masks.shape != frames.shape[:3] or (effects is not None and effects.shape != masks.shape):
        raise ValueError("expected T,H,W masks")
    edit = masks != 0
    n, h, w = edit.shape
    if n < 3 or min(h, w) < 16 or not edit.any():
        return fallback.copy(), np.zeros_like(edit, bool)
    unsafe = edit if effects is None else edit | (effects != 0)
    bad = _untrusted_donors(frames, unsafe, fallback)
    poses, quality, fields, model = _pose(frames, maximum_filter(bad, size=(1, 7, 7)))
    use = np.flatnonzero(quality >= .5)
    coords = _atlas_coords(poses, use, edit, fields, model)
    if coords is None or len(use) < 3:
        return fallback.copy(), np.zeros_like(edit, bool)
    queries, grid, pts = coords
    atlas = _build(frames, bad, poses, use, grid, pts, fields, model)
    return _project(atlas, queries, edit, fallback)

