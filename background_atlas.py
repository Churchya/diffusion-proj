"""Recover occluded background from other frames of a short, offline clip.

A single affine motion model is appropriate for camera pans/zooms over a
largely static background. Registration and texture estimation use only
visible input pixels. Unsupported pixels retain the Video-OSOR prediction.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import ndimage as nd


class _Level(NamedTuple):
    grey: np.ndarray
    mask: np.ndarray
    points: np.ndarray
    values: np.ndarray
    jacobian: np.ndarray


def _sample(image, x, y):
    return nd.map_coordinates(image, [y, x], order=1, mode="nearest", prefilter=False)


def _pyramid(image, mask):
    """Precompute sampled template gradients for inverse compositional alignment."""
    grey = (image[..., 1].astype(np.float32) * 0.60
            + image[..., 0].astype(np.float32) * 0.30
            + image[..., 2].astype(np.float32) * 0.10)
    mask = nd.maximum_filter(mask, 13)
    levels = []
    for level, scale in enumerate((1, 2, 4, 8)):
        if level:
            grey = nd.gaussian_filter(grey, 0.90)[::2, ::2].copy()
            mask = mask[::2, ::2].copy()
        stride = max(1, 6 // scale)
        h, w = grey.shape
        # arange, rather than negative grid extents, handles small videos.
        xx, yy = np.meshgrid(np.arange(3, w - 3, stride), np.arange(3, h - 3, stride))
        valid = ~mask[yy, xx]
        yy, xx = yy[valid], xx[valid]
        gx = (grey[yy, xx + 1] - grey[yy, xx - 1]) * 0.5
        gy = (grey[yy + 1, xx] - grey[yy - 1, xx]) * 0.5
        edges = gx * gx + gy * gy > 2.25
        x, y = xx[edges].astype(np.float32), yy[edges].astype(np.float32)
        points = np.stack([x, y, np.ones_like(x)], axis=0)
        jac = np.hstack([gx[edges, None] * points.T, gy[edges, None] * points.T])
        levels.append(_Level(grey, mask, points, grey[yy[edges], xx[edges]], jac))
    return levels


def _visible(mask, x, y, margin):
    h, w = mask.shape
    ix = np.clip((x + 0.5).astype(np.int32), 0, w - 1)
    iy = np.clip((y + 0.5).astype(np.int32), 0, h - 1)
    return ((x > margin) & (y > margin) & (x < w - 1 - margin)
            & (y < h - 1 - margin) & ~mask[iy, ix])


def _align(source, target, initial, adjacent):
    """Robust, coarse-to-fine affine fit. Both foreground regions are excluded."""
    transform = initial.copy()
    for level in ((3, 2, 1, 0) if adjacent else (2, 1, 0)):
        _, _, points, values, jac = source[level]
        grey, mask, *_ = target[level]
        if len(values) < 80:
            continue
        transform[:2, 2] /= 2 ** level
        for _ in range(10 if adjacent and level else 5):
            x, y = transform[:2] @ points
            valid = _visible(mask, x, y, 1)
            if valid.sum() < 60:
                break
            residual = _sample(grey, x, y) - values
            residual -= np.median(residual[valid])
            weights = valid / (1 + (residual / (5 + 2 * level)) ** 2)
            weighted = jac.T * weights
            step = np.linalg.solve(weighted @ jac + np.eye(6) * 1e-5, weighted @ residual)
            update = np.eye(3)
            update[:2] += step.reshape(2, 3)
            if not np.all(np.isfinite(update)) or np.max(np.abs(update[:2, :2] - np.eye(2))) > 0.1:
                break
            transform = transform @ np.linalg.inv(update)
            if np.linalg.norm(step.reshape(2, 3) * [grey.shape[1], grey.shape[0], 1]) < 0.012:
                break
        transform[:2, 2] *= 2 ** level
    return transform


def _quality(source, target, transform):
    """Median and 85th percentile alignment error on visible image edges."""
    x, y = transform[:2] @ source[0].points
    valid = _visible(target[0].mask, x, y, 2)
    if valid.sum() < 128:
        return 1000.0, 1000.0
    warped = _sample(target[0].grey, x[valid], y[valid])
    return np.percentile(np.abs(warped - source[0].values[valid]), [50, 85])


def _seed(source, target):
    def high_pass(pyramid):
        level = pyramid[1]
        filtered = level.grey - nd.gaussian_filter(level.grey, 2.0)
        filtered[level.mask] = 0
        return np.fft.rfft2(filtered)

    spectrum = high_pass(target) * high_pass(source).conj()
    corr = np.fft.irfft2(spectrum / (abs(spectrum) + 1e-6), s=target[1].grey.shape)
    y, x = np.unravel_index(corr.argmax(), corr.shape)
    h, w = corr.shape
    initial = np.eye(3)
    if corr[y, x] >= 0.04:
        y, x = (y + h // 2) % h - h // 2, (x + w // 2) % w - w // 2
        initial[:2, 2] = [x * 2, y * 2]
    return initial


def _register(images, masks):
    """Map the middle frame's coordinates to each frame, correcting drift."""
    pyramid = [_pyramid(image, mask) for image, mask in zip(images, masks)]
    n = len(pyramid)
    anchor = n // 2
    transforms = np.repeat(np.eye(3)[None], n, axis=0)
    quality = np.zeros((n, 2))
    for sign in (1, -1):
        for i in range(anchor + sign, n if sign == 1 else -1, sign):
            j = i - sign
            source, target = pyramid[j], pyramid[i]
            pair = _align(source, target, _seed(source, target), True)
            error = _quality(source, target, pair)
            if error[0] > 5 or error[1] > 15:
                alternative = _align(source, target, np.eye(3), True)
                if np.sum(_quality(source, target, alternative)) < np.sum(error):
                    pair = alternative
            chained = pair @ transforms[j]
            direct = _align(pyramid[anchor], target, chained, False)
            q_direct = _quality(pyramid[anchor], target, direct)
            q_chain = _quality(pyramid[anchor], target, chained)
            if sum(q_direct) <= sum(q_chain) + 0.5:
                transforms[i], quality[i] = direct, q_direct
            else:
                transforms[i], quality[i] = chained, q_chain
    area = np.linalg.det(transforms[:, :2, :2])
    trusted = (quality[:, 0] < 6) & (quality[:, 1] < 16) & (area > 0.35) & (area < 2.5)
    return transforms, trusted


def _consensus(colors, frame_ids):
    """One vote per frame. Missing observations sort last (sentinel = 512)."""
    seen = colors[:, :, 0] < 256
    n_seen = seen.sum(axis=0)
    columns = np.arange(len(n_seen))
    ordered = np.sort(colors, axis=0)
    upper = ordered[n_seen // 2, columns].astype(np.float32)
    lower = ordered[np.maximum((n_seen - 1) // 2, 0), columns]
    median = 0.5 * (upper + lower)

    agrees = seen & (np.abs(colors - median).max(axis=2) <= 15.0)
    votes = agrees.sum(axis=0)
    first = frame_ids[np.argmax(agrees, axis=0)]
    last = frame_ids[len(frame_ids) - 1 - np.argmax(agrees[::-1], axis=0)]
    # A person can reveal a background only after walking away. Requiring a
    # vote on *each* side would discard that information near the clip ends.
    keep = (votes >= 3) & (votes >= 0.5 * n_seen) & ((last - first) >= 3)
    mean = (colors * agrees[:, :, None]).sum(axis=0) / np.maximum(votes[:, None], 1)
    return keep, 0.5 * median + 0.5 * mean


def _project_mask(mask, frame_to_atlas):
    y, x = np.nonzero(mask)
    u, v = frame_to_atlas[:2, :2] @ np.stack([x, y], axis=0) + frame_to_atlas[:2, 2:]
    return y, x, u, v


def _unchanged_footprints(image, prediction):
    """A donor must not bring back a removed shadow or reflection.

    Require all four bilinear samples to agree with the *source frame's*
    temporal prediction within 12 levels per channel (8-bit RGB). A dark
    texture is fine when the model left it alone.
    """
    delta = np.abs(image.astype(np.int16) - prediction)
    ok = np.max(delta, axis=2) <= 12
    return ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]


def _build_atlas(images, masks, transforms, frame_ids, baseline):
    _, h, w, _ = images.shape
    inverse = np.linalg.inv(transforms[frame_ids])
    corners = np.array([[0, w - 1, w - 1, 0], [0, 0, h - 1, h - 1], [1, 1, 1, 1]])
    points = (inverse @ corners)[:, :2]
    x0, y0 = np.floor(np.min(points, axis=(0, 2))).astype(int) - 2
    x1, y1 = np.ceil(np.max(points, axis=(0, 2))).astype(int) + 3
    if x1 - x0 > 3 * w or y1 - y0 > 3 * h:
        return None  # Do not allocate an unbounded canvas on unreliable geometry.
    inverse[:, 0, 2] -= x0
    inverse[:, 1, 2] -= y0

    shape = (y1 - y0, x1 - x0)
    needed = np.zeros(shape, bool)
    for transform, j in zip(inverse, frame_ids):
        _, _, u, v = _project_mask(masks[j], transform)
        needed[np.rint(v).astype(int), np.rint(u).astype(int)] = True
    rows, cols = np.nonzero(nd.maximum_filter(needed, 7))

    # Reject interpolation footprints touching the object or its 5-pixel halo.
    halos = [nd.maximum_filter(masks[j], 11) for j in frame_ids]
    stable = [_unchanged_footprints(images[j], baseline[j]) for j in frame_ids]
    color = np.zeros((*shape, 3), dtype=np.float32)
    support = np.zeros(shape, dtype=np.float32)
    # Only visit projected targets. Bound scratch space on longer clips.
    block = max(1, min(16000, 1_600_000 // len(frame_ids)))
    for start in range(0, len(rows), block):
        u, v = cols[start:start + block], rows[start:start + block]
        world = np.stack([u + x0, v + y0, np.ones(len(u))], axis=0)
        colors = np.full((len(frame_ids), len(u), 3), 512, dtype=np.int16)
        for row, j in enumerate(frame_ids):
            x, y = transforms[j, :2] @ world
            valid = np.flatnonzero((x > 2) & (y > 2) & (x < w - 3) & (y < h - 3))
            covered = halos[row][np.rint(y[valid]).astype(int), np.rint(x[valid]).astype(int)]
            obs = valid[~covered]
            xx = np.floor(x[obs]).astype(int)
            yy = np.floor(y[obs]).astype(int)
            obs = obs[stable[row][yy, xx]]
            if len(obs):
                for channel in range(3):
                    colors[row, obs, channel] = _sample(images[j, :, :, channel], x[obs], y[obs])
        keep, estimate = _consensus(colors, frame_ids)
        color[v[keep], u[keep]] = estimate[keep]
        support[v[keep], u[keep]] = 1
    return inverse, color, support


def _paired(trusted):
    """Drop isolated registration hits; they do not support a track."""
    pair = trusted[1:] & trusted[:-1]
    return np.r_[False, pair] | np.r_[pair, False]


def _enough_support(supported, targets):
    """Recoverable foreground must be the norm, not a few accidental hits."""
    return 3 * supported >= 2 * targets


def _refine_atlas_torch(images, masks, transforms, frame_ids, baseline, targets, audit, device):
    """GPU-accelerated atlas build + per-frame blending (mathematically equivalent to CPU path)."""
    import torch
    import torch.nn.functional as F

    _, h, w, _ = images.shape
    inverse = np.linalg.inv(transforms[frame_ids])
    corners = np.array([[0, w - 1, w - 1, 0], [0, 0, h - 1, h - 1], [1, 1, 1, 1]])
    points = (inverse @ corners)[:, :2]
    x0, y0 = np.floor(np.min(points, axis=(0, 2))).astype(int) - 2
    x1, y1 = np.ceil(np.max(points, axis=(0, 2))).astype(int) + 3
    if x1 - x0 > 3 * w or y1 - y0 > 3 * h:
        return baseline.copy()
    inverse[:, 0, 2] -= x0
    inverse[:, 1, 2] -= y0

    ah, aw = int(y1 - y0), int(x1 - x0)
    dev = torch.device(device)
    n_f = len(frame_ids)

    imgs_sel = torch.from_numpy(images[frame_ids]).to(dev)   # (N, H, W, 3) uint8
    base_sel = torch.from_numpy(baseline[frame_ids]).to(dev) # (N, H, W, 3) uint8
    masks_bool_t = torch.from_numpy(masks[frame_ids]).to(dev)  # (N, H, W) bool
    inv_t = torch.from_numpy(inverse[:, :2].astype(np.float32)).to(dev)  # (N, 2, 3)

    # Project masked coordinates to atlas canvas on GPU to find needed texels
    needed_t = torch.zeros((ah, aw), dtype=torch.float32, device=dev)
    proj_cache = []
    for idx in range(n_f):
        yx = torch.nonzero(masks_bool_t[idx], as_tuple=False)  # (K, 2)
        if yx.numel() == 0:
            proj_cache.append(None)
            continue
        yf = yx[:, 0].float()
        xf = yx[:, 1].float()
        mat = inv_t[idx]
        u = mat[0, 0] * xf + mat[0, 1] * yf + mat[0, 2]
        v = mat[1, 0] * xf + mat[1, 1] * yf + mat[1, 2]
        ui = torch.round(u).long().clamp(0, aw - 1)
        vi = torch.round(v).long().clamp(0, ah - 1)
        needed_t[vi, ui] = 1.0
        proj_cache.append((yx[:, 0], yx[:, 1], u, v))

    needed_dil = F.max_pool2d(needed_t[None, None], kernel_size=7, stride=1, padding=3)[0, 0] > 0.5
    rc = torch.nonzero(needed_dil, as_tuple=False)  # (M_all, 2) -> (row, col)
    if rc.numel() == 0:
        if audit is not None:
            audit["supported_targets"] = 0
        return baseline.copy()
    rows_t = rc[:, 0]
    cols_t = rc[:, 1]

    # Precompute halos & stability masks on GPU once
    halos_t = F.max_pool2d(masks_bool_t.float().unsqueeze(1), kernel_size=11, stride=1, padding=5).squeeze(1) > 0.5
    delta = (imgs_sel.to(torch.int16) - base_sel.to(torch.int16)).abs().amax(dim=-1) <= 12
    stable_t = delta[:, :-1, :-1] & delta[:, 1:, :-1] & delta[:, :-1, 1:] & delta[:, 1:, 1:]

    imgs_nchw = imgs_sel.permute(0, 3, 1, 2).float()  # (N, 3, H, W)
    tf_t = torch.from_numpy(transforms[frame_ids, :2].astype(np.float32)).to(dev)  # (N, 2, 3)
    fids_t = torch.from_numpy(frame_ids.astype(np.int64)).to(dev)
    f_idx = torch.arange(n_f, device=dev).unsqueeze(1)

    color_t = torch.zeros((ah, aw, 3), dtype=torch.float32, device=dev)
    support_t = torch.zeros((ah, aw), dtype=torch.float32, device=dev)

    m_total = rows_t.shape[0]
    block = 32768
    for start in range(0, m_total, block):
        u_idx = cols_t[start:start + block]
        v_idx = rows_t[start:start + block]
        m = u_idx.shape[0]
        u_world = u_idx.float() + float(x0)
        v_world = v_idx.float() + float(y0)
        world = torch.stack([u_world, v_world, torch.ones_like(u_world)], dim=0)  # (3, M)

        xy = torch.einsum("nij,jm->nim", tf_t, world)  # (N, 2, M)
        x = xy[:, 0, :]
        y = xy[:, 1, :]

        in_b = (x > 2.0) & (y > 2.0) & (x < (w - 3.0)) & (y < (h - 3.0))
        rx = torch.round(x).long().clamp(0, w - 1)
        ry = torch.round(y).long().clamp(0, h - 1)
        fx = torch.floor(x).long().clamp(0, w - 2)
        fy = torch.floor(y).long().clamp(0, h - 2)
        valid = in_b & (~halos_t[f_idx, ry, rx]) & stable_t[f_idx, fy, fx]

        gx = 2.0 * x / float(w - 1) - 1.0
        gy = 2.0 * y / float(h - 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # (N, 1, M, 2)
        sampled = F.grid_sample(imgs_nchw, grid, mode="bilinear", padding_mode="border", align_corners=True)
        colors = sampled.squeeze(2).permute(0, 2, 1)  # (N, M, 3)
        colors = torch.where(valid.unsqueeze(-1), colors, torch.full_like(colors, 512.0))

        n_seen = valid.sum(dim=0)
        ordered = torch.sort(colors, dim=0).values
        col_idx = torch.arange(m, device=dev)
        upper = ordered[(n_seen // 2).clamp(max=n_f - 1), col_idx]
        lower = ordered[((n_seen - 1) // 2).clamp(min=0, max=n_f - 1), col_idx]
        median = 0.5 * (upper + lower)

        agrees = valid & ((colors - median.unsqueeze(0)).abs().amax(dim=2) <= 15.0)
        votes = agrees.sum(dim=0)
        a_int = agrees.to(torch.int32)
        first = fids_t[a_int.argmax(dim=0)]
        last = fids_t[n_f - 1 - a_int.flip(0).argmax(dim=0)]

        keep = (votes >= 3) & (votes.float() >= 0.5 * n_seen.float()) & ((last - first) >= 3)
        mean = (colors * agrees.unsqueeze(-1).float()).sum(dim=0) / votes.clamp(min=1).unsqueeze(-1).float()
        estimate = 0.5 * median + 0.5 * mean

        kv = v_idx[keep]
        ku = u_idx[keep]
        color_t[kv, ku] = estimate[keep]
        support_t[kv, ku] = 1.0

    # Density filter + per-frame blending completely on GPU
    density_t = F.avg_pool2d(
        F.pad(support_t[None, None], (2, 2, 2, 2), mode="replicate"),
        kernel_size=5, stride=1,
    )[0, 0]
    # Pack [color(3), support(1), density(1)] into (1, 5, Ah, Aw) for single grid_sample per frame
    atlas_5ch = torch.cat(
        [color_t.permute(2, 0, 1), support_t.unsqueeze(0), density_t.unsqueeze(0)], dim=0
    ).unsqueeze(0)

    out_sel = base_sel.clone()
    supported = 0
    for idx in range(n_f):
        proj = proj_cache[idx]
        if proj is None:
            continue
        yi, xi, u, v = proj
        gu = 2.0 * u / float(max(aw - 1, 1)) - 1.0
        gv = 2.0 * v / float(max(ah - 1, 1)) - 1.0
        grid = torch.stack([gu, gv], dim=-1).view(1, 1, -1, 2)
        samp = F.grid_sample(atlas_5ch, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :]
        donor_raw = samp[:3].transpose(0, 1)  # (K, 3)
        mass = samp[3]                         # (K,)
        nearby = samp[4]                       # (K,)

        accept = (mass > 0.85) & (nearby > 0.6)
        if not accept.any():
            continue

        valid_map = torch.zeros((1, 1, h, w), dtype=torch.float32, device=dev)
        valid_map[0, 0, yi[accept], xi[accept]] = 1.0
        if h < 8 or w < 8 or not ((-F.max_pool2d(-valid_map, kernel_size=8, stride=1)) > 0.5).any():
            continue

        supported += 1
        # Exact chessboard distance clamped to [0, 4]: sum of 0..3 erosions (out-of-bounds = 1 like SciPy)
        e = valid_map
        inward = e
        for _ in range(3):
            e = -F.max_pool2d(-F.pad(e, (1, 1, 1, 1), value=1.0), kernel_size=3, stride=1)
            inward = inward + e

        alpha = ((nearby - 0.60) / 0.25).clamp(0.0, 1.0) * accept.float()
        alpha = alpha * (inward[0, 0, yi, xi] * 0.25)
        donor = donor_raw / mass.clamp(min=0.001).unsqueeze(1)
        old = out_sel[idx, yi, xi].float()
        rgb = torch.round(old + alpha.unsqueeze(1) * (donor - old)).clamp(0.0, 255.0).to(torch.uint8)
        out_sel[idx, yi, xi] = rgb

    if audit is not None:
        audit["supported_targets"] = supported
    if not _enough_support(supported, targets):
        return baseline.copy()
    if audit is not None:
        audit["action"] = "registered transfer"
    out = baseline.copy()
    out[frame_ids] = out_sel.cpu().numpy()
    return out


def refine_atlas(
    images: np.ndarray,
    masks: np.ndarray,
    baseline: np.ndarray,
    *,
    audit=None,
    pre_registered=None,
    device=None,
) -> np.ndarray:
    """Refine uint8 RGB [T,H,W,3] with binary [T,H,W] masks; no clean inputs.

    Operates after Video-OSOR, before compression. Only the nonzero mask
    region is writable, so any effects handled outside the mask are preserved.
    Foreground that never clears or has no reliable alignment is left alone.
    """
    if images.dtype != np.uint8 or baseline.dtype != np.uint8:
        raise TypeError("input and baseline must be uint8 RGB")
    if images.ndim != 4 or images.shape[-1] != 3 or images.shape != baseline.shape:
        raise ValueError("input and baseline must have matching [T,H,W,3] shapes")
    if masks.shape != images.shape[:3]:
        raise ValueError("expected one matching [H,W] mask per frame")
    masks = masks != 0
    out = baseline.copy()
    targets = int(masks.any(axis=(1, 2)).sum())
    if audit is not None:
        audit.update(targets=targets, action="insufficient evidence")
    if len(images) < 4 or min(images.shape[1:3]) < 16 or not masks.any():
        return out

    try:
        if pre_registered is not None:
            transforms, trusted = pre_registered
        else:
            transforms, trusted = _register(images, masks)
        paired = _paired(trusted)
        frame_ids = np.flatnonzero(paired)
        possible = int(masks[paired].any(axis=(1, 2)).sum())
        if audit is not None:
            audit.update(registered=int(trusted.sum()), paired_targets=possible)
        # Shortcut: even perfect donors could not meet the support criterion.
        if len(frame_ids) < 4 or not _enough_support(possible, targets):
            return out
        if device is not None and str(device).startswith("cuda"):
            return _refine_atlas_torch(images, masks, transforms, frame_ids, baseline, targets, audit, device)
        atlas = _build_atlas(images, masks, transforms, frame_ids, baseline)
    except np.linalg.LinAlgError:
        return out  # Degenerate geometry: retain the diffusion prediction.
    if atlas is None:
        return out
    inverse, color, support = atlas
    density = nd.uniform_filter(support, size=5)
    supported = 0
    for transform, j in zip(inverse, frame_ids):
        y, x, u, v = _project_mask(masks[j], transform)
        mass = _sample(support, u, v)
        nearby = _sample(density, u, v)
        accept = (mass > 0.85) & (nearby > 0.6)
        if not accept.any():
            continue
        # Normalized convolution excludes rejected texels instead of
        # interpolating zeros at support boundaries. Feather sparse edges.
        alpha = np.clip((nearby - 0.60) / 0.25, 0, 1) * accept
        # Do not treat a few scattered border pixels as visible background.
        # Require one contiguous block the size of the model's latent stride.
        valid = np.zeros_like(masks[j])
        valid[y[accept], x[accept]] = True
        if not nd.minimum_filter(valid, 8, mode="constant").any():
            continue
        supported += 1
        # Taper one half-stride inside the support, never outside the mask.
        inward = nd.distance_transform_cdt(valid, metric="chessboard")[y, x]
        alpha *= np.clip(inward / 4.0, 0, 1)
        donor = np.stack([_sample(color[:, :, c], u, v) for c in range(3)], axis=1)
        donor /= np.maximum(mass[:, None], 0.001)
        old = baseline[j, y, x].astype(np.float32)
        rgb = np.rint(old + alpha[:, None] * (donor - old))
        out[j, y, x] = np.clip(rgb, 0, 255).astype(np.uint8)
    if audit is not None:
        audit["supported_targets"] = supported
    if not _enough_support(supported, targets):
        return baseline.copy()
    if audit is not None:
        audit["action"] = "registered transfer"
    return out
