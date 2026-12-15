"""Local Witness Transfer (LWT): a conservative integer-motion challenger.

Inputs: observed RGB, supplied hole, and an already inpainted baseline.
No filenames, pose, scene labels, weights, or clean references. The caller
owns evaluation. The baseline is a fallback only, not a source of observations.

Each edit needs a real unmasked observation of its own estimated surface
point. A sole observation additionally needs nearby multi-view witnesses.
Neither masking nor patch checks guarantee correct registration or segmentation.
Designed for short clips at preview resolution; memory scales with the sampled
motion canvases. A failed registration returns the unmodified baseline.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_opening,
    gaussian_filter,
    label,
    maximum_filter,
    median_filter,
    minimum_filter,
    uniform_filter,
)


def _features(frame, good):
    """Normalized 7x7 patches at high-pass extrema with a visible margin."""
    f = frame.mean(axis=2, dtype=np.float32)
    d = np.abs(f - uniform_filter(f, 3))
    valid = minimum_filter(good, 9, mode="constant", cval=0)
    threshold = max(1., np.percentile(d[valid], 60) * .7) if valid.any() else 1.
    y, x = np.where((d == maximum_filter(d, 5)) & (d >= threshold) & valid)
    if len(y) > 1000:
        ix = np.argpartition(-d[y, x], 999)[:1000]
        y, x = y[ix], x[ix]
    v = sliding_window_view(f, (7, 7))[y - 3, x - 3].reshape(len(y), 49)
    v -= v.mean(axis=1, keepdims=True)
    v /= np.maximum(1., (v * v).sum(axis=1, keepdims=True) ** .5)
    return np.column_stack((y, x)), v


def _vote(fa, fb, shape):
    """Rank integer displacement ballots; broad coverage favors camera motion."""
    ra, ha = fa
    rb, hb = fb
    if not len(ha) or not len(hb):
        return []
    # Mutual maxima only. A repeated texture cannot vote twice per feature.
    sim = ha @ hb.T
    m = sim.argmax(axis=1)
    quality = sim[np.arange(len(m)), m]
    ok = (quality > .965) & (sim.argmax(axis=0)[m] == np.arange(len(m)))
    a, b = ra[ok], rb[m[ok]]
    vec, n = np.unique(b - a, axis=0, return_counts=True)
    peaks = []
    for i in np.argsort(n)[::-1][:5]:
        if n[i] < 5:
            break
        pts = a[((b - a) == vec[i]).all(axis=1)] / shape
        span = np.ptp(pts, axis=0)
        if span.max() < .09:
            continue
        border = ((pts < .12) | (pts > .88)).any(axis=1).sum()
        rank = (.3 + span.prod()) * np.sqrt(n[i]) + border * .1
        peaks.append((float(rank), int(n[i]), tuple(vec[i])))
    return sorted(peaks, reverse=True)


def _tracks(rgb, vis):
    """Require a reliable primary track and at most one additional surface."""
    n, h, w = vis.shape
    features = [_features(f, b) for f, b in zip(rgb, vis)]
    anchor = max(range(n), key=lambda t: len(features[t][0]))
    votes = [_vote(features[anchor], b, (h, w)) for b in features]
    if not all(v and v[0][1] >= 10 and v[0][0] >= 1.6 for v in votes):
        return []
    camera = np.asarray([v[0][2] for v in votes])
    local = camera.copy()
    supported = np.zeros(n, bool)
    for t, v in enumerate(votes):
        if t == anchor:
            supported[t] = True
        elif len(v) >= 2 and v[1][1] >= max(6, .025 * v[0][1]):
            local[t] = v[1][2]
            supported[t] = True
    if supported.sum() >= .75 * n and np.ptp(local - camera, axis=0).max() > 4:
        # Re-register a weak frame against a trusted neighboring anchor.
        for t in np.flatnonzero(~supported):
            for j in sorted(np.flatnonzero(supported), key=lambda k: abs(t - k))[:3]:
                vv = _vote(features[j], features[t], (h, w))
                if len(vv) > 1 and vv[1][1] >= 6:
                    local[t] = local[j] + vv[1][2]
                    supported[t] = True
                    break
        if supported.all():
            return [camera, local]
    return [camera]


class _Track:
    """Translate into a padded common canvas, without interpolation or wrapping."""

    def __init__(self, offset, shape):
        n, h, w = shape
        self.offset = offset
        self.box = (n, h + np.ptp(offset[:, 0]), w + np.ptp(offset[:, 1]))
        origins = offset.max(axis=0) - offset
        self.tiles = [np.s_[y:y+h, x:x+w] for y, x in origins]

    def align(self, x):
        y = np.zeros(self.box + x.shape[3:], x.dtype)
        for t, tile in enumerate(self.tiles):
            y[t][tile] = x[t]
        return y

    def pull(self, v):
        return np.stack([v[tile] for tile in self.tiles])


def _steady(path, rgb, visible):
    """A majority of exact recurrences supports the fixed-exposure shortcut."""
    m = path.align(visible)
    x = path.align(rgb)
    pairs = m[:-1] & m[1:]
    equal = np.all(x[:-1] == x[1:], axis=3)
    return (pairs & equal).sum() > .7 * pairs.sum()


def _agreement(path, raw, visible):
    """Check chromaticity and normalized gradients on valid intersections."""
    v = path.align(raw).astype(np.float32)
    valid = path.align(visible)
    n = valid.sum(axis=0)
    mean = (v * valid[..., None]).sum(axis=0) / np.maximum(1., n[..., None])
    k = (v * mean).sum(axis=3) / np.maximum(1., (mean * mean).sum(axis=2))
    expected = k[..., None] * mean
    err = np.abs(np.minimum(expected, 255.) - v).mean(axis=3)
    col = (np.minimum(5., err) * valid).sum(axis=0) / np.maximum(1, n)
    lum = v.mean(axis=3)

    def deviation(axis):
        g = np.roll(lum, 1, axis)
        ok = valid & np.roll(valid, 1, axis)
        if axis == 1:
            ok[:, 0, :] = False
        else:
            ok[:, :, 0] = False
        grad = (lum - g) / (lum + g + 10.)
        count = np.maximum(1., ok.sum(axis=0))
        mu = (grad * ok).sum(axis=0) / count
        return (np.minimum(.2, np.abs(grad - mu)) * ok).sum(axis=0) / count

    structure = .5 * (deviation(1) + deviation(2))
    return 1. / (1. + (col / .95) ** 2 + (structure / .023) ** 2), n


def _straighten(owner, path, raw, valid):
    """Snap near-collinear boundaries only when visible edges corroborate them."""
    if not owner.any():
        return owner
    values = path.align(raw).astype(np.float32)
    bounds = []
    for transpose in (False, True):
        reg = owner.T if transpose else owner
        rows = reg.any(axis=1)
        a = values.swapaxes(1, 2) if transpose else values
        wt = valid.swapaxes(1, 2) if transpose else valid
        for rev in (False, True):
            roi = reg[rows, ::-1] if rev else reg[rows]
            y = np.flatnonzero(rows)
            pos = np.argmax(roi, axis=1)
            med = int(np.median(pos))
            if np.mean(np.abs(pos - med) <= 3) < .8:
                return owner
            v = a[:, :, ::-1] if rev else a
            m = wt[:, :, ::-1] if rev else wt
            scores = []
            for x in range(max(1, med - 3), min(med + 4, v.shape[2])):
                ok = m[:, y, x - 1] & m[:, y, x]
                if ok.sum() < max(15, .1 * ok.size):
                    continue
                u0, v0 = v[:, y, x - 1][ok], v[:, y, x][ok]
                jump = np.abs(u0 - v0).sum(axis=-1) / (30. + (u0 + v0).sum(axis=-1))
                scores.append((float(np.median(jump)), x))
            if not scores:
                return owner
            quality, pixel = max(scores)
            if quality < .04:
                return owner
            bounds.append(reg.shape[1] - pixel if rev else pixel)
    x0, x1, y0, y1 = bounds
    snapped = np.zeros_like(owner)
    snapped[y0:y1, x0:x1] = True
    return snapped if (owner & snapped).sum() > .9 * (owner | snapped).sum() else owner


def _belongs(camera, path, raw, visible, steady):
    """Assign local motion. Filling a hole here never authorizes changing RGB."""
    valid = path.align(visible)
    n = valid.sum(axis=0)
    if steady:
        x = path.align(raw)
        lo = np.where(valid[..., None], x, 255).min(axis=0)
        hi = np.where(valid[..., None], x, 0).max(axis=0)
        support = np.all(lo == hi, axis=2) & (n >= 2)
    else:
        score, _ = _agreement(path, raw, visible)
        base, counts = _agreement(camera, raw, visible)
        inv = path.align(camera.pull(base * (counts >= 2)))
        cam = (inv * valid).sum(axis=0) / np.maximum(1, n)
        difference = score - cam
        valid2 = n >= 2
        smooth = uniform_filter(valid2.astype(np.float32), 5)
        support = (
            valid2 & (score > .23)
            & (uniform_filter((difference + .1) * valid2, 5) > .2 * smooth)
        )
    seed = binary_opening(support, structure=np.ones((3, 3), bool))
    cc, _ = label(binary_closing(seed, iterations=2))
    sizes = np.bincount(cc.ravel())
    keep = sizes >= max(50, int(.004 * visible.shape[1] * visible.shape[2]))
    keep[0] = False
    owner = binary_fill_holes(keep[cc])
    if not steady:
        for radius in (3, 7):
            owner = median_filter(owner, (1, 2 * radius + 1))
            owner = median_filter(owner, (2 * radius + 1, 1))
        owner = _straighten(owner, path, raw, valid)
    return path.pull(owner)


def _nth(x, valid, q):
    """Nearest order statistic, with explicit neutral value at zero support."""
    n = valid.sum(axis=0)
    if x.ndim > valid.ndim:
        valid = valid[..., None]
    ordered = np.sort(np.where(valid, x, np.inf), axis=0)
    y, col = np.indices(n.shape)
    out = ordered[np.rint(q * np.maximum(0, n - 1)).astype(int), y, col]
    return np.where(np.isfinite(out), out, 0.)


def _fit(x, y, reg):
    """Reweighted ridge fit to downweight isolated cast shadows and mismatches."""
    w = np.ones(len(y))
    for _ in range(5):
        xw = x.T * w
        coeff = np.linalg.solve(xw @ x + reg, xw @ y)
        err = y - x @ coeff
        spread = np.median(np.abs(err)) + .004
        w = 1. / (1. + (err / (2. * spread)) ** 4)
    return coeff


def _gains(logv, valid):
    """Estimate smooth log-intensity ratios relative to common anchor frames."""
    t, h, w = valid.shape
    inside = valid.any(axis=0)
    rows, cols = np.where(inside)
    if not len(rows):
        return np.zeros_like(logv)
    y, x = np.indices((h, w), np.float32)
    y = 2. * (y - rows.min()) / max(1, np.ptp(rows)) - 1.
    x = 2. * (x - cols.min()) / max(1, np.ptp(cols)) - 1.
    p = 6

    def basis(s):
        return np.polynomial.chebyshev.chebvander(s.clip(-1, 1), p).astype(np.float32)

    u, v = basis(y), basis(x)
    powers = [(i, k - i) for k in range(p + 1) for i in range(k + 1)]
    # Reduce the effective degree on narrow surfaces to avoid extrapolating
    # a localized shadow as if it were the ambient illumination.
    scale_y = max(1., .9 * h / max(np.ptp(rows), 1))
    scale_x = max(1., .9 * w / max(np.ptp(cols), 1))
    penalty = np.asarray([
        .00006 * ((i * scale_y + j * scale_x) / 4.) ** 6 + 1.e-8 for i, j in powers
    ])
    data = np.stack([u[:, :, i] * v[:, :, j] for i, j in powers], axis=-1)
    sy, sx = np.indices((h, w))
    pts = np.where(inside & (sy % 4 == 1) & (sx % 4 == 1))
    design = data[pts].astype(float)
    masks = valid[:, pts[0], pts[1]]
    ys = logv[:, pts[0], pts[1]].astype(float)
    coef = np.zeros((t, design.shape[1]))
    anchors = np.unique(np.rint(np.linspace(0, t - 1, min(5, t))).astype(int))
    for i in range(t):
        for j in anchors:
            if i == j:
                continue
            ok = masks[i] & masks[j]
            if ok.sum() < len(powers) * 2:
                continue
            coef[i] += _fit(design[ok], ys[i, ok] - ys[j, ok], np.diag(ok.sum() * penalty))
    z = (coef.astype(np.float32) @ data.reshape(-1, len(powers)).T).reshape((t, h, w))
    return np.clip(z / len(anchors), -.85, .85)


def _prepare(path, raw, vis, own):
    values = path.align(raw).astype(np.float32)
    valid = path.align(vis & own)
    logv = np.log(np.maximum(.5, values.mean(axis=3)))
    gains = _gains(logv, valid)
    ambient = _nth(logv - gains, valid, .8)
    shade = np.clip(logv - gains - ambient, -1., 0.)
    return values, valid, logv, gains, shade


def _actor(mask, camera):
    """Estimate occluder motion without a separate permanently blocked region."""
    occ = camera.align(mask)
    covered = camera.align(np.ones_like(mask))
    permanent = (occ.sum(axis=0) == covered.sum(axis=0)) & (covered.sum(axis=0) >= 3)
    moving = mask & ~camera.pull(permanent)
    pos = []
    for f in moving:
        y, x = np.where(f)
        if not len(x):
            return None
        pos.append((y.mean(), x.mean()))
    motion = np.rint(np.asarray(pos) - pos[0]).astype(int)
    track = _Track(motion, mask.shape)
    aligned = track.align(moving)
    central = aligned.sum(axis=0) >= len(mask) * .5
    agreement = (aligned & central).sum() / max(1, (aligned | central).sum())
    return track if agreement > .7 else None


def _refine(logv, gains, valid):
    """Interpolate small gain residuals only, not the reconstructed texture."""
    for scale in (41, 17):
        residual = logv - gains
        center = _nth(residual, valid, .5)
        err = residual - center
        good = valid & (valid.sum(axis=0) >= 3) & (logv > 3.) & (logv < 5.52)
        weight = good / (1. + (err / .095) ** 4)
        mu = uniform_filter(weight * err, (1, scale, scale))
        total = uniform_filter(weight, (1, scale, scale))
        gains = gains + .9 * mu / np.maximum(.15, total)
    return gains


def _shadow(mask, paths, items, trajectory, bias=.022):
    """Find darkening that follows the subject, rather than either surface."""
    shadow = np.zeros_like(mask, np.float32)
    if trajectory is None:
        return shadow
    ok = np.zeros_like(mask)
    for path, (_, valid, _, _, shade) in zip(paths, items):
        support = valid.sum(axis=0) >= 3
        for t, tile in enumerate(path.tiles):
            yes = valid[t][tile] & support[tile]
            shadow[t][yes] = shade[t][tile][yes]
            ok[t] |= yes
    obs = trajectory.align(shadow)
    seen = trajectory.align(ok)
    tendency = _nth(obs, seen, .5)
    trust = seen.sum(axis=0) >= max(3, len(mask) // 4)
    total = gaussian_filter(trust.astype(np.float32), .8)
    corrected = gaussian_filter(tendency * trust, .8) / np.maximum(.2, total)
    attenuation = np.minimum(0., corrected + bias)
    return trajectory.pull(attenuation)


def _extended(mask, rgb, paths, actor):
    """Exclude near-mask colors moving with the subject. Never extend writes."""
    if actor is None or any(np.ptp(actor.offset - p.offset, axis=0).max() < 4 for p in paths):
        return maximum_filter(mask, (1, 5, 5))
    valid = actor.align(~mask)
    values = actor.align(rgb)
    low = np.where(valid[..., None], values, 255).min(axis=0)
    high = np.where(valid[..., None], values, 0).max(axis=0)
    still = ((high.astype(np.int16) - low) <= 1).all(axis=2)
    observed = valid.sum(axis=0) >= max(3, len(mask) // 2)
    nearby = maximum_filter(mask, (1, 19, 19))
    return mask | (nearby & actor.pull(still & observed))


def _certificate(valid, values, center, steady):
    """Require real exposure and direct corroboration at pixel or patch scale."""
    count = valid.sum(axis=0)
    residual = np.abs(values - center).mean(axis=3)
    if steady:
        agreeing = (residual < .25) & valid
        dual = agreeing.sum(axis=0) >= np.maximum(2, .55 * count)
    else:
        agreeing = (residual <= 5.) & valid
        dual = (agreeing.sum(axis=0) >= 2) & (_nth(residual, valid, .5) <= 5.)
        local = uniform_filter(dual.astype(np.float32), 9)
        possible = uniform_filter((count >= 2).astype(np.float32), 9)
        dual &= local > .55 * possible

    # If exactly one frame sees this location, that same frame must supply
    # at least eight neighboring points with independent multi-view support.
    side = 19 if steady else 11
    agreeing = (residual <= (.25 if steady else 3.)) & valid
    credible = uniform_filter(
        (agreeing & dual).astype(np.float32), (1, side, side), mode="constant"
    ) * side**2
    single = (count == 1) & (valid & (np.rint(credible) >= 8)).any(axis=0)
    return dual | single, count


def _direct(path, parts, mask, own, base, shadow, steady, diagnostics):
    """Only an accepted point can overwrite the supplied fallback."""
    values, valid, _, gains, _ = parts
    if not steady:
        values *= np.exp(-path.align(shadow) - gains)[..., None]
    center = _nth(values, valid, .53)
    support, count = _certificate(valid, values, center, steady)
    for t, tile in enumerate(path.tiles):
        use = support[tile] & mask[t] & own[t]
        cand = center[tile][use]
        if not steady:
            cand *= np.exp(gains[t][tile][use])[:, None]
        base[t][use] = np.rint(cand).clip(0, 255)

    if diagnostics is not None:
        target = mask & own
        n = path.pull(count)
        z = path.pull(support)
        details = dict(
            total=int(target.sum()),
            zero=int((target & (n == 0)).sum()),
            one=int((target & (n == 1)).sum()),
            single_accepted=int((target & (n == 1) & z).sum()),
            dual_accepted=int((target & (n >= 2) & z).sum()),
        )
        diagnostics.setdefault("cert", []).append(details)


def recover(raw, m, b, *, diagnostics=None):
    """Return restored uint8 RGB and a bool map of actual changes from b.

    Shapes: raw and b are [frames, rows, columns, 3], m is the matching
    Boolean hole. The optional diagnostics dictionary receives counts
    and estimated translations only. None of the inputs is modified.
    """
    if (raw.ndim != 4 or raw.shape != b.shape or raw.shape[-1] != 3
            or raw.shape[:3] != m.shape or raw.dtype != np.uint8
            or b.dtype != np.uint8 or m.dtype != bool):
        raise ValueError("Expected aligned RGB uint8 clips and a Boolean mask")
    dst = b.copy()
    if not m.any() or min(m.shape[1:]) < 10 or len(m) < 3:
        return dst, np.zeros_like(m)

    # Zero before all calculations: source RGB *inside* the supplied mask
    # cannot affect registration, photometry, or replacement values.
    raw = np.where(m[..., None], np.uint8(0), raw)
    visible = ~maximum_filter(m, (1, 7, 7))
    paths = [_Track(a, m.shape) for a in _tracks(raw, visible)]
    if not paths:
        return dst, np.zeros_like(m)

    steady = _steady(paths[0], raw, visible)
    if len(paths) > 1:
        ownership = _belongs(*paths, raw, visible, steady)
        owns = [~ownership, ownership]
    else:
        owns = [np.ones_like(m)]
    if diagnostics is not None:
        diagnostics.update(
            steady=bool(steady),
            n_alternate=int(owns[-1].sum()) if len(paths) > 1 else 0,
            paths=[p.offset.tolist() for p in paths],
        )

    actor = _actor(m, paths[0])
    clean = ~_extended(m, raw, paths, actor)
    if steady:
        items = [
            (p.align(raw).astype(np.float32), p.align(clean & o), None, None, None)
            for p, o in zip(paths, owns)
        ]
        shade = None
    else:
        # Estimate attached shadow, re-fit lighting without the marked dark
        # samples, then pool corrected attenuation once more in actor space.
        items = [_prepare(p, raw, clean, o) for p, o in zip(paths, owns)]
        shade = _shadow(m, paths, items, actor)
        refined = []
        for path, (values, valid, logv, _, _) in zip(paths, items):
            dark = path.align(shade)
            lit = valid & (dark > -.045)
            gains = _gains(logv - dark, lit)
            gains = _refine(logv - dark, gains, lit)
            expected = _nth(logv - gains - dark, valid, .55)
            new = np.clip(logv - gains - expected, -1., 0.)
            refined.append((values, valid, logv, gains, new))
        items = refined
        shade = _shadow(m, paths, items, actor, .007)

    for path, parts, own in zip(paths, items, owns):
        _direct(path, parts, m, own, dst, shade, steady, diagnostics)
    return dst, np.any(dst != b, axis=-1)
