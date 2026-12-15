"""Layered Exposure Bundle (LEB): motion-aware, training-free video repair.

A moving occluder can hide different independently moving surfaces. A single
camera alignment imposes a trajectory across both, and a velocity inferred
from the foreground may represent neither. Here phase correlations propose
a dominant motion plus an optional second layer; motion-aligned appearance
evidence estimates the extent of the secondary layer. A joint robust exposure
solve separates smooth light changes from per-point appearance.

This offline postprocessor assumes up to two rigid translating surfaces
and smooth multiplicative illumination. It does not synthesize content
that never became visible. Uncertain repairs retain the supplied fallback.
Repeated textures, rapid deformation, drift at motion boundaries and
consistent shadows can still defeat the checks. NumPy and SciPy only.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.ndimage import (
    gaussian_filter,
    maximum_filter,
    uniform_filter,
    binary_closing,
    binary_opening,
    binary_fill_holes,
)


def _phase_images(frames, masks):
    """Diagonal phase proxy with masked endpoints suppressed."""
    lum = frames.mean(axis=-1, dtype=np.float32)
    # A bounded normalized difference proxy for local phase.
    src = lum[:, 1:, 1:]
    dst = lum[:, :-1, :-1]
    support = ~(masks[:, 1:, 1:] | masks[:, :-1, :-1])
    x = (src - dst) / (src + dst + 24.0)
    signal = np.zeros_like(lum)
    signal[:, :-1, :-1] = np.tanh(12 * x) * support
    return fft.rfft2(signal, axes=(-2, -1), workers=1)


def _peaks(first, second, shape, limit=3):
    h, w = shape
    cross = first.conj() * second
    mag = np.abs(cross)
    scale = max(np.mean(mag) * 0.01, 1e-10)
    corr = fft.irfft2(cross / np.maximum(mag, scale), s=shape, workers=1)
    flat = corr.ravel()
    candidates = np.argpartition(-flat, limit - 1)[:limit]
    order = candidates[np.argsort(-flat[candidates], kind='stable')]
    y, x = np.divmod(order, w)
    y = np.where(y > h // 2, y - h, y)
    x = np.where(x > w // 2, x - w, x)
    # Reject null sidelobes and possible phase wraps.
    score = flat[order]
    ok = (score >= 6 * corr.std()) & (np.abs(x) < w * 0.45) & (np.abs(y) < h * 0.45)
    return np.column_stack((y[ok], x[ok])), score[ok]


def _fat(masks, radius):
    return maximum_filter(masks, size=(1, 2 * radius + 1, 2 * radius + 1), mode='constant')


def _descriptor(rgb, forbidden):
    # Local normalized high-pass plus chroma distinguish repeated surfaces
    # despite exposure drift; soft normalization protects dark pixels.
    luma = rgb.mean(-1, dtype=np.float32)
    valid = (~forbidden).astype(np.float32)
    log = np.log(luma + 6.0)
    smooth = gaussian_filter(log * valid, sigma=(0, 2, 2))
    smooth /= np.maximum(gaussian_filter(valid, sigma=(0, 2, 2)), 0.02)
    dy, dx = np.gradient(log, axis=(1, 2))
    red = (rgb[..., 0] - luma) / (luma + 24.0)
    blue = (rgb[..., 2] - luma) / (luma + 24.0)
    feature = np.stack(
        (30.0 * red, 30.0 * blue, 24.0 * (log - smooth), 20.0 * dy, 20.0 * dx, 6.0 * log),
        -1,
    )
    feature[forbidden] = 0.0
    return feature.astype(np.float32)


def _score_pose(y, x, source, anchor, exclude, shift):
    """Scattered outer probes identify broadly supported background motion."""
    h, w = exclude.shape
    sy = y + shift[0]
    sx = x + shift[1]
    keep = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    sy = sy[keep]
    sx = sx[keep]
    good = ~exclude[sy, sx]
    if int(good.sum()) < 64:
        return - np.inf
    delta = source[sy[good], sx[good]] - anchor[y[keep][good], x[keep][good]]
    # Brightness drift is normal, texture drift is not.
    delta[:, -1] -= np.median(delta[:, -1])
    error = np.abs(delta).mean(axis=1)
    return float(np.mean(1.0 / (1.0 + (error / 0.9)**2)))


def _tracks(frames, hidden, feat):
    """Translation hypotheses from the central anchor to every source."""
    n, h, w = hidden.shape
    ref = n // 2
    spectra = _phase_images(frames, hidden)
    y, x = np.mgrid[2:h - 2:2, 2:w - 2:2]
    outer = np.minimum(np.minimum(y, h - y) / h, np.minimum(x, w - x) / w)
    ok = (outer < 0.16) & (~hidden[ref, y, x])
    y, x = y[ok], x[ok]
    back = np.zeros((n, 2), np.int32)
    front = np.zeros_like(back)
    valid = np.zeros((2, n), bool)
    valid[:, ref] = True
    for t in range(n):
        if t == ref:
            continue
        shifts, quality = _peaks(spectra[ref], spectra[t], (h, w))
        if not len(shifts):
            continue
        eligible = (quality >= max(0.045, 0.17 * quality[0]))
        shifts = shifts[eligible][:2]
        if not len(shifts):
            continue
        support = [_score_pose(y, x, feat[t], feat[ref], hidden[t], d) for d in shifts]
        best = int(np.argmax(support))
        if support[best] < 0.28:
            continue
        back[t] = shifts[best]
        valid[0, t] = True
        if len(shifts) > 1:
            front[t] = shifts[1 - best]
            valid[1, t] = True
    if int(valid[0].sum()) < 3:
        return []
    layers = [(back, valid[0])]
    span = np.linalg.norm(front - back, axis=1)
    if int((valid[1] & (span >= 2.0)).sum()) >= max(3, n // 3):
        layers.append((front, valid[1]))
    return layers


def _atlas(shifts, h, w):
    """Rectangular canvas and per-frame slices; never wrap outside a frame."""
    offset = shifts.max(0) - shifts
    windows = [(slice(y, y + h), slice(x, x + w)) for y, x in offset]
    shape = tuple((np.array([h, w]) + offset.max(0)).tolist())
    return windows, shape


def _mean_layer(features, allowed, track):
    """Estimate feature reliability on each motion's own canvas."""
    d, enabled = track
    n, h, w, c = features.shape
    windows, shape = _atlas(d, h, w)
    mass = np.zeros(shape, np.float32)
    model = np.zeros((*shape, c), np.float32)
    for t, s in enumerate(windows):
        if enabled[t]:
            mass[s] += allowed[t]
            model[s] += features[t] * allowed[t, ..., None]
    model /= np.maximum(mass[..., None], 1.0)
    evidence = np.zeros((n, h, w), np.float32)
    for t, s in enumerate(windows):
        if not enabled[t]:
            continue
        delta = np.abs(features[t] - model[s])
        delta[..., 5] *= 0.34
        err = delta.mean(axis=-1)
        evidence[t] = np.where(mass[s] >= 3.0, 1.0 / (0.45 + err), 0.0)
    return evidence


def _ownership(features, hidden, tracks):
    """A coherent material should move with a consistent appearance."""
    n, h, w = hidden.shape
    back = tracks[0]
    if len(tracks) == 1:
        return np.zeros_like(hidden)
    front = tracks[1]
    p = _mean_layer(features, ~hidden, front)
    windows, shape = _atlas(front[0], h, w)
    matte = np.zeros_like(hidden)
    for _ in range(2):
        b = _mean_layer(features, ~(hidden | matte), back)
        num = np.zeros(shape, np.float32)
        den = np.zeros(shape, np.float32)
        for t, s in enumerate(windows):
            if not (front[1][t] and back[1][t]):
                continue
            valid = (~hidden[t]) & (p[t] > 0.0)
            # The second iteration may have cleared every background sample
            # at a location. Absence of support is not evidence for a layer.
            prior = np.where(matte[t], 0.30, 1.0)
            bg = np.where(b[t] > 0.0, b[t], prior)
            vote = (p[t] - bg) / (p[t] + bg + 0.05)
            num[s] += valid * vote
            den[s] += valid
        # Coherence priors operate on aligned coordinates, not in camera
        # coordinates, so uncovered secondary textures can cross a mask.
        score = gaussian_filter(num - 0.055 * den, 1.0) / np.maximum(
            1.0, gaussian_filter(den, 1.0)
        )
        support = binary_opening(score > 0.0, iterations=2)
        support = binary_closing(support, iterations=3)
        for t, s in enumerate(windows):
            if front[1][t]:
                matte[t] = support[s]
    return matte


def _grid(track, area, pattern, probe=False):
    """Collect image coordinates of canonical material points across time."""
    shifts, enabled = track
    n, h, w = area.shape
    windows, shape = _atlas(shifts, h, w)
    if isinstance(pattern, int):
        offset = 0 if probe else pattern // 2
        y, x = np.mgrid[offset:shape[0]:pattern, offset:shape[1]:pattern]
        y = y.ravel()
        x = x.ravel()
    else:
        active = np.zeros(shape, bool)
        for t, s in enumerate(windows):
            if enabled[t]:
                active[s] |= (area[t] & pattern[t])
        y, x = np.where(active)
    dy, dx = (shifts - shifts.max(axis=0)).T
    ys = y[None] + dy[:, None]
    xs = x[None] + dx[:, None]
    t = np.arange(n)[:, None]
    ok = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w) & enabled[:, None]
    np.clip(ys, 0, h - 1, out=ys)
    np.clip(xs, 0, w - 1, out=xs)
    ok &= area[t, ys, xs]
    return ys, xs, ok


def _basis(h, w):
    """Low-frequency cosine basis on the image plane, shared by all layers."""
    f = [(j, i) for j in range(4) for i in range(5) if i + j <= 5]
    basis = []
    for j, i in f:
        y = np.cos((np.arange(h) + 0.5) * j * np.pi / h)
        x = np.cos((np.arange(w) + 0.5) * i * np.pi / w)
        basis.append(y[:, None] * x[None, :])
    penalty = np.array([0.08 * (1.0 + (i * i + j * j) / 3.0)**2 for j, i in f])
    return np.stack(basis, axis=-1), penalty


def _bundle(frames, unsafe, tracks, front):
    """Joint Schur elimination of all latent pixel brightness parameters.

    log L(t,x) ~= material_intensity(k,u) + smooth_lighting(t,x),
    with observed correspondence x = u + d(k,t). The two layers share
    frame lighting, not their albedos. Robust iterations limit moving-shadow
    contamination. Samples are separated from each uncertain plane boundary.
    """
    n, h, w = unsafe.shape
    phi, ridge = _basis(h, w)
    f = len(ridge)
    stride = max(2, round(np.sqrt(h * w / 1700)))
    groups = []
    t = np.arange(n)[:, None]
    lum = frames.mean(-1)
    for k, track in enumerate(tracks):
        allowed = ~_fat((front != k), 1)
        y, x, ok = _grid(track, allowed, stride)
        ok &= ~unsafe[t, y, x]
        brightness = lum[t, y, x]
        ok &= (brightness >= 9) & (brightness <= 248)
        use = ok.sum(axis=0) >= 3
        if use.any():
            groups.append((
                ok[:, use],
                np.log(np.maximum(1.0, brightness[:, use])),
                phi[y[:, use], x[:, use]],
            ))
    if not groups:
        return np.zeros((n, h, w), np.float32)
    valid, obs, design = (np.concatenate(g, axis=1) for g in zip(*groups))
    weight = valid.astype(np.float64)
    r, c = weight.shape
    initial = np.where(valid, obs, 0.0).sum(0) / np.maximum(1.0, weight.sum(0))
    if np.quantile(np.abs(obs - initial)[valid], 0.85) < 0.006:
        return np.zeros((n, h, w), np.float32)
    # Start with a very smooth field, not an interpolant of moving shadows.
    # Then allow local corrections only where robust residuals support them.
    for scale, smooth in ((0.10, 64.0), (0.065, 16.0), (0.045, 4.0), (0.03, 1.0), (0.024, 1.0)):
        mass = weight.sum(axis=0).clip(min=1e-4)
        wd = weight[:, :, None] * design
        mean = (weight * obs).sum(axis=0) / mass
        rhs = (wd.swapaxes(1, 2) @ (obs - mean)[..., None]).reshape(n * f)
        a = wd.swapaxes(1, 2) @ design
        z = (wd.swapaxes(0, 1) / np.sqrt(mass)[:, None, None]).reshape(c, r * f)
        lhs = -(z.T @ z)
        for i in range(n):
            sl = slice(i * f, (i + 1) * f)
            lhs[sl, sl] += a[i] + np.diag(smooth * ridge)
        beta = np.linalg.solve(lhs, rhs).reshape(n, f)
        corrected = obs - np.einsum('tcf,tf->tc', design, beta)
        intercept = (weight * corrected).sum(axis=0) / mass
        err = corrected - intercept
        # Occluder-cast shadows are negative outliers in log intensity.
        # Allow highlights, but not their domination of a point estimate.
        robust_scale = np.where(err < 0.0, scale, 1.5 * scale)
        weight = valid / (1.0 + (err / robust_scale)**2)**1.5
    light = np.einsum('hwf,tf->thw', phi, beta, optimize=True)
    return light.clip(-0.65, 0.65).astype(np.float32)


def _consensus(samples, valid):
    """Robust target-independent material RGB in exposure-normalized space."""
    n, k = valid.shape
    count = valid.sum(axis=0)
    indices = np.arange(k)
    brightness = np.where(valid, samples.mean(axis=2), np.inf)
    order = np.argsort(brightness, axis=0, kind='stable')
    # Occluders can darken neighboring material beyond the object mask.
    # A moderate upper quantile, not the brightest individual observation,
    # determines a provisional cluster. Require repeated support.
    pivot = order[np.maximum(0, np.rint(0.75 * (count - 1)).astype(int)), indices]
    center = samples[pivot, indices]
    gap = np.abs(samples - center).mean(axis=2)
    tol = 5.0 + 0.025 * center.mean(axis=1)
    cluster = (gap <= tol) & valid
    agreed = cluster.sum(axis=0)
    weight = cluster / (1.0 + (gap / tol)**2)
    denom = weight.sum(axis=0).clip(min=0.001)
    color = np.einsum('tc,tcj->cj', weight, samples) / denom[:, None]
    noise = ((np.abs(samples - color).mean(axis=2) * weight).sum(axis=0) / denom)
    accept = (agreed >= 2) & (agreed >= 0.45 * count)
    return color, noise, accept


def _checks(frames, mask, baseline, tracks, front, unknown, light, scale):
    """Certify exposed sources with *other* frames at nearby material points.

    Only a photometrically accurate track may use smaller mask margins or a
    single disoccluded pixel. A local witness is verified by at least two
    OTHER unmasked frames, all outside the original conservative exclusion.
    Failed checks count, not just the positive votes.
    """
    n, h, w = mask.shape
    t = np.arange(n)[:, None]
    raw_error = np.abs(frames.astype(np.float32) - baseline).mean(axis=-1)
    forbidden = mask | unknown | (raw_error > 12.0)
    full = forbidden | _fat(mask, 3)
    passed = np.zeros_like(mask)
    checked = np.zeros_like(mask)
    _, upper = scale
    tol = max(2.0, 2.0 * upper + 0.5)
    if upper > 5.0:
        return full, passed
    # Reproject only near the edit. Points on the disoccluded surface can
    # also be seen far from the mask in a different source frame.
    region = _fat(mask, 10)
    for k, track in enumerate(tracks):
        y, x, ok = _grid(track, front == k, region)
        strict = ok & ~full[t, y, x]
        candidate = ok & ~forbidden[t, y, x]
        eligible = strict.sum(axis=0)
        if not (eligible >= 2).any():
            continue
        rgb = frames[t, y, x].astype(np.float32) * np.exp(-light[t, y, x, None])
        for i in range(n):
            count = eligible - strict[i]
            ids = np.flatnonzero(candidate[i] & (count >= 2))
            if not len(ids):
                continue
            differences = np.abs(rgb[:, ids] - rgb[i, ids]).mean(axis=2)
            agreement = (differences <= tol) & strict[:, ids]
            agreement[i] = False
            loc = i, y[i, ids], x[i, ids]
            checked[loc] = True
            votes = agreement.sum(axis=0)
            passed[loc] = (votes >= 2) & (2 * votes >= count[ids])
    # Diagnose an undersupplied mask from held-out exterior annuli. Do
    # not borrow a nominally unmasked ring that often resembles the object.
    guard = full.copy()
    for r in (3, 2, 1):
        ring = _fat(mask, r) & ~_fat(mask, r - 1)
        probes = ring & checked
        if int(probes.sum()) < 64 or passed[probes].mean() < 0.88:
            break
        guard[ring] = forbidden[ring]
    # The excluded collar is now classified as unreliable. It must also
    # not certify OR veto neighboring donors as if it were background.
    checked &= ~guard
    passed &= ~guard
    stable = np.zeros_like(mask)
    for k in range(len(tracks)):
        area = front == k
        # At an extended disocclusion there may be no second observation
        # for a whole patch. Expand the witness radius conservatively:
        # larger contexts need more support and stricter agreement.
        clean = np.ones_like(mask)
        for size, required, ratio in ((15, 24, 0.94), (31, 64, 0.975), (63, 128, 0.99)):
            window = (1, size, size)
            count = uniform_filter(
                (area & checked).astype(np.float32), size=window, mode="constant"
            ) * size**2
            votes = uniform_filter(
                (area & passed).astype(np.float32), size=window, mode="constant"
            ) * size**2
            clean &= (count < 8.0) | (votes >= 0.90 * count)
            stable |= area & clean & (count >= required) & (votes >= ratio * count)
    return guard, stable & ~guard


def _recover_shaded(radiance, available, y, x, shape, material, noise, usable):
    """Reconsider disputed points using neighboring material as a light probe.

    For motion-aligned appearances, estimate excess shadow from achromatic
    darkening relative to a repeated clean mode. The pixel being repaired
    does not contribute to its own local attenuation estimate. Accept a new
    consensus only if an original, uncorrected donor supports its brightness.
    """
    n, h, w = shape
    support = usable & (available.sum(axis=0) >= 4)
    disputed = (~usable) & (available.sum(axis=0) >= 2)
    if int(support.sum()) < 32 or not disputed.any():
        return
    bright = material.mean(axis=1)
    corrected = radiance.copy()
    for t in range(n):
        observed = radiance[t]
        lum = observed.mean(axis=1)
        ratio = (lum + 2.0) / (bright + 2.0)
        deviation = np.abs(observed - ratio[:, None] * material).mean(axis=1)
        valid = (support & available[t] & (bright > 18.0) & (deviation < 4.0)
               & (ratio > 0.35) & (ratio < 1.06))
        if int(valid.sum()) < 16:
            continue
        # Locally piecewise smooth, excluding occluded coordinates.
        yc, xc = y[t, valid], x[t, valid]
        residual = -np.log(ratio[valid])

        def neighbors(values):
            arr = np.zeros((h, w), np.float32)
            arr[yc, xc] = values
            return (uniform_filter(arr, size=7, mode="constant") * 49.0 - arr)[y[t], x[t]]

        count = neighbors(1.0)
        denom = np.maximum(1.0, count)
        avg = neighbors(residual) / denom
        stdev = np.sqrt(np.maximum(0.0, neighbors(residual**2) / denom - avg**2))
        steady = (count >= 10.0) & (avg > 0.035) & (stdev < 0.11) & available[t]
        correction = np.exp(np.clip(avg - 0.2 * stdev, 0.0, 0.7))
        corrected[t, steady] *= correction[steady, None]
    estimate, sigma, accepted = _consensus(corrected, available)
    # Never extrapolate a high value unsupported by raw visible material.
    gap = np.abs(radiance - estimate).mean(axis=2)
    seen = (available & (gap <= 5.0)).any(axis=0)
    accept = accepted & disputed & seen & (sigma < 4.0)
    material[accept] = estimate[accept]
    noise[accept] = sigma[accept]
    usable[accept] = True


def _render(frames, mask, baseline, unsafe, tracks, front, loglight, certified=None):
    n, h, w = mask.shape
    t = np.arange(n)[:, None]
    out = baseline.copy()
    used = np.zeros_like(mask)
    for k, track in enumerate(tracks):
        y, x, ok = _grid(track, front == k, mask)
        available = ok & ~unsafe[t, y, x]
        approved = (
            available & certified[t, y, x]
            if certified is not None
            else np.zeros_like(available)
        )
        selected = (available.sum(axis=0) >= 2) | approved.any(axis=0)
        if not selected.any():
            continue
        y = y[:, selected]
        x = x[:, selected]
        ok = ok[:, selected]
        available = available[:, selected]
        gain = np.exp(loglight[t, y, x])
        # Out-of-frame and masked samples have zero evidence and zero weight.
        rgb = frames[t, y, x].astype(np.float32)
        rgb[~available] = 0.0
        radiance = rgb / gain[..., None]
        material, sigma, usable = _consensus(radiance, available)
        _recover_shaded(radiance, available, y, x, mask.shape, material, sigma, usable)
        # The center may be visible only once. A rigid surface certificate
        # from its neighborhood permits that one observation, not invention.
        single = (available.sum(axis=0) == 1) & approved[:, selected].any(axis=0)
        usable |= single
        rows, cells = np.nonzero(ok & mask[t, y, x] & usable)
        if not len(cells):
            continue
        loc = (rows, y[rows, cells], x[rows, cells])
        proposal = material[cells] * gain[rows, cells, None]
        before = baseline[loc].astype(np.float32)
        gap = np.abs(proposal - before).mean(axis=1)
        floor = 0.5 + sigma[cells]
        alpha = np.clip((gap - floor) / np.maximum(1.0, floor), 0.0, 1.0)
        candidate = np.rint(before + alpha[:, None] * (proposal - before))
        out[loc] = candidate.clip(0, 255).astype(np.uint8)
        used[loc] = alpha > 0.0
    return out, used


def _refine(frames, hidden, tracks, initial, light):
    """Refine moving matte in its own coordinates using calibrated RGB.

    Front occlusion can lower coherence even for a correct world translation.
    In contrast, a fixed material point on the front object should be visible
    in every unmasked valid projection. Compare both, avoiding hard decisions
    for never-exposed holes surrounded by a different surface.
    """
    if len(tracks) < 2:
        return initial, np.zeros_like(initial)
    n, h, w = hidden.shape
    rgb = frames.astype(np.float32) * np.exp(-light[..., None])
    t = np.arange(n)[:, None]
    reliability = []
    for k, track in enumerate(tracks):
        allowed = np.ones_like(hidden)
        y, x, visible = _grid(track, allowed, 1)
        visible &= ~hidden[t, y, x]
        colors = rgb[t, y, x]
        mid, _, _ = _consensus(colors, visible)
        deviation = np.abs(colors - mid).mean(axis=2)
        tolerance = 1.5 + 0.015 * mid.mean(axis=1)
        # Continuous scores avoid forcing a binary label on smooth regions.
        match = 1.0 / (1.0 + (deviation / tolerance)**2)
        score = np.zeros_like(light)
        valid = np.nonzero(visible)
        a, b = valid
        score[a, y[valid], x[valid]] = match[valid]
        reliability.append(score)
    windows, shape = _atlas(tracks[1][0], h, w)
    total = np.zeros(shape, np.float32)
    count = np.zeros(shape, np.float32)
    for i, s in enumerate(windows):
        if not (tracks[0][1][i] and tracks[1][1][i]):
            continue
        ok = ~hidden[i]
        b, p = reliability[0][i], reliability[1][i]
        ratio = (p - b) + 0.35 * (p - 0.60)
        total[s] += ok * ratio
        count[s] += ok
    # Infer unknowns from a neighborhood of the registered material, rather
    # than assuming a masked point belongs to the world motion by default.
    minimum = gaussian_filter(count, 0.8)
    score = gaussian_filter(total, 0.8) / np.maximum(1.0, minimum)
    local = gaussian_filter(total, 3.0) / np.maximum(1.0, gaussian_filter(count, 3.0))
    value = np.where(minimum >= 2.0, score, local)
    # Only bridge an unobserved hole. If a moving object has an actual
    # opening, evidence for seeing through it takes precedence.
    shape_mask = binary_closing(binary_opening(value > 0.02), iterations=2)
    shape_mask |= (binary_fill_holes(shape_mask) & (count < 2))
    uncertain = (count < 2) & (~shape_mask) & (local > -0.10)
    front = initial.copy()
    unknown = np.zeros_like(hidden)
    for i, s in enumerate(windows):
        if tracks[1][1][i]:
            front[i] = shape_mask[s]
            unknown[i] = uncertain[s]
        else:
            unknown[i] = True
    return front, unknown


def _certificate(frames, hidden, tracks, front, light):
    """Check transfer on each motion's offset lattice, outside its fit grid.

    Different motion layers can share some image coordinates; this is an
    inference confidence check, not an independent test split.
    """
    n, h, w = hidden.shape
    t = np.arange(n)[:, None]
    stride = max(2, round(np.sqrt(h * w / 1700)))
    errors = []
    for k, track in enumerate(tracks):
        y, x, ok = _grid(track, front == k, stride, probe=True)
        ok &= ~hidden[t, y, x]
        samples = frames[t, y, x].astype(np.float32) * np.exp(-light[t, y, x, None])
        for delta in (n // 3, 2 * n // 3):
            valid = ok & np.roll(ok, delta, axis=0)
            gap = samples - np.roll(samples, delta, axis=0)
            errors.append(np.abs(gap[valid]).mean(axis=1))
    err = np.concatenate(errors)
    if len(err) < 128:
        return None
    median, upper = np.quantile(err, [0.50, 0.75])
    if upper > 0.05 * 255.0:
        return None
    return float(median), float(upper)


def _protect(frames, mask, baseline, proposed, used, scale):
    """Keep the previous estimate where the correction is below uncertainty."""
    old = baseline.astype(np.float32)
    candidate = proposed.astype(np.float32)
    delta = np.abs(candidate - old).mean(axis=3)
    if not used.any():
        return baseline.copy(), np.zeros_like(mask)
    median, upper = scale
    # A coherent low-amplitude repair can still be indistinguishable from
    # motion error. Check the proposal, not an oracle, at the sequence level.
    # Require a material change: a one-percent intensity floor and
    # twice the upper quartile of off-grid disagreement plus rounding.
    if np.median(delta[used]) <= max(0.01 * 255.0, 1.0 + 2.0 * upper):
        return baseline.copy(), np.zeros_like(mask)
    gap = np.abs(frames.astype(np.float32) - old).mean(axis=-1)
    outer = ~mask
    lost = np.median(gap[outer]) if outer.any() else 0.0
    # Exterior discrepancies estimate the background noise floor.
    # Require local edit evidence to protect an over-wide supplied mask.
    inside = uniform_filter(gap * mask, size=(1, 5, 5)) / np.maximum(
        0.04, uniform_filter(mask.astype(np.float32), size=(1, 5, 5))
    )
    changed = np.clip((inside - (lost + 1.0)) / (2.0 + 2.0 * lost), 0.0, 1.0)
    amount = changed * np.clip((delta - median - 0.5) / (upper + 0.5), 0.0, 1.0)
    valid = used & (amount > 0.0)
    out = baseline.copy()
    out[valid] = np.rint(
        old[valid] + amount[valid, None] * (candidate[valid] - old[valid])
    ).clip(0, 255).astype(np.uint8)
    return out, valid


def _window(rgb, mask, baseline):
    unsafe = _fat(mask, 3)
    feat = _descriptor(rgb, unsafe)
    tracks = _tracks(rgb, unsafe, feat)
    if not tracks:
        return baseline.copy(), np.zeros_like(mask)
    front = _ownership(feat, unsafe, tracks)
    light = _bundle(rgb, unsafe, tracks, front)
    front, unknown = _refine(rgb, unsafe, tracks, front, light)
    scale = _certificate(rgb, unsafe | unknown, tracks, front, light)
    if scale is None:
        return baseline.copy(), np.zeros_like(mask)
    reject, certified = _checks(rgb, mask, baseline, tracks, front, unknown, light, scale)
    proposal, used = _render(
        rgb, mask & ~unknown, baseline, reject, tracks, front, light, certified
    )
    return _protect(rgb, mask, baseline, proposal, used, scale)


def recover_layered(rgb, mask, baseline):
    """Repair a previous erasure using exposed, aligned observations.

    Parameters
    ----------
    rgb : uint8 ndarray, shape (T, H, W, 3)
        Observed RGB frames. The object is still present.
    mask : ndarray, shape (T, H, W)
        Nonzero marks the editable region. No true footprint is assumed.
    baseline : uint8 ndarray, same shape as rgb
        Prior erasure. Neither input RGB nor the prior is modified.

    Returns
    -------
    restored : uint8 ndarray
        Corrected video. Every pixel outside the mask equals the baseline.
    supported : bool ndarray
        Locations with a positive proposal weight. Integer rounding can
        leave a supported pixel unchanged; count actual changes separately.

    Notes
    -----
    Bidirectional, not streaming. Long clips use blocks of up to 16 output
    frames with up to four context frames on each side. The memory required
    for the motion canvases still scales with image area and motion span.
    """
    if rgb.ndim != 4 or rgb.shape != baseline.shape or rgb.shape[-1] != 3:
        raise ValueError("Expected matching T,H,W,3 images")
    if rgb.dtype != np.uint8 or baseline.dtype != np.uint8 or mask.shape != rgb.shape[:3]:
        raise ValueError("Expected uint8 images and T,H,W mask")
    mask = np.asarray(mask, dtype=bool)
    n, h, w = mask.shape
    if n < 3 or min(h, w) < 16 or not mask.any() or mask.all():
        return baseline.copy(), np.zeros_like(mask)
    if n <= 24:
        return _window(rgb, mask, baseline)
    out = baseline.copy()
    used = np.zeros_like(mask)
    for block in np.array_split(np.arange(n), (n + 15) // 16):
        lo = max(0, int(block[0]) - 4)
        hi = min(n, int(block[-1]) + 5)
        pred, supported = _window(rgb[lo:hi], mask[lo:hi], baseline[lo:hi])
        out[block] = pred[block - lo]
        used[block] = supported[block - lo]
    return out, used
