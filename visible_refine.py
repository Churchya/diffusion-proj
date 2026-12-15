"""Optional two-sided visible-background correction for Video-OSOR.

Unlike the archived SATR studies, this uses the pipeline's actual completed
flows and supplied masks. No additional model, geometry solver, or GT.
"""
import numpy as np
import torch
from torch.nn import functional as F


def _sample(tensor, xy):
    h, w = tensor.shape[-2:]
    grid = xy * xy.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1
    return F.grid_sample(tensor, grid[None, None], align_corners=True)[0, :, 0].T


def _witness(t, step, xy, flows, rgb, blocked, radius):
    """First visible sample along each track. Broken tracks stay broken."""
    n, _, h, w = rgb.shape
    direction, reverse = ("b", "f") if step < 0 else ("f", "b")
    live = torch.ones(len(xy), dtype=torch.bool)
    seen = torch.zeros_like(live)
    color = torch.zeros(len(xy), 3)
    for _ in range(radius):
        s = t + step
        if not 0 <= s < n or not live.any():
            break
        forward = flows["flow_" + direction][t]
        backward = flows["flow_" + reverse][s]
        valid = flows["valid_" + direction][t]
        back_valid = flows["valid_" + reverse][s]
        if any(field is None for field in (forward, backward, valid, back_valid)):
            break
        projected = xy + _sample(forward.cpu().float(), xy)
        cycle = projected + _sample(backward.cpu().float(), projected) - xy
        live &= (projected[:, 0] >= 0) & (projected[:, 0] <= w - 1)
        live &= (projected[:, 1] >= 0) & (projected[:, 1] <= h - 1)
        live &= (_sample(valid.cpu().float(), xy)[:, 0] > .999)
        live &= (_sample(back_valid.cpu().float(), projected)[:, 0] > .999)
        live &= torch.linalg.vector_norm(cycle, dim=1) <= .75
        take = live & (_sample(blocked[s:s+1], projected)[:, 0] < 1e-6)
        if take.any():
            color[take] = _sample(rgb[s:s+1].float(), projected[take])
            seen |= take
            live &= ~take
        xy, t = projected, s
    return color, seen


@torch.inference_mode()
def refine(frames, masks, baseline, flows, radius=6):
    """Return RGB in the original order, retaining baseline outside edits.

    Only short shots with reliable flow in both directions are eligible.
    All thresholds are conservative heuristics in 8-bit RGB, not a score.
    """
    if frames.shape != baseline.shape or frames.shape[:3] != masks.shape:
        raise ValueError("input, mask and prediction must be frame-aligned")
    if not flows or len(frames) < 3 or min(frames.shape[1:3]) < 2 or not masks.any():
        return baseline
    if any(len(flows.get(k, ())) != len(frames)
           for k in ("valid_b", "valid_f", "flow_b", "flow_f")):
        return baseline
    rgb = torch.from_numpy(frames).permute(0, 3, 1, 2)
    # Never copy an object boundary, or a shadow/reflection that the
    # existing eraser considered worth editing.
    unsafe = torch.from_numpy(masks != 0)
    old = torch.from_numpy(baseline)
    # Bound temporary RGB storage by one frame rather than the clip.
    for t in range(len(frames)):
        unsafe[t] |= (rgb[t].permute(1, 2, 0).short() - old[t]).abs().amax(-1) > 6
    blocked = F.max_pool2d(unsafe[:, None].float(), 5, 1, 2)
    out = baseline.copy()
    for t in range(1, len(frames) - 1):
        y, x = np.nonzero(masks[t])
        if not len(y):
            continue
        xy = torch.from_numpy(np.stack((x, y), axis=1)).float()
        past, a = _witness(t, -1, xy, flows, rgb, blocked, radius)
        future, b = _witness(t, 1, xy, flows, rgb, blocked, radius)
        candidate = (past + future) / 2
        # Never use a consensus of generated pixels. Keep subtle differences
        # intact rather than trading correct fine texture for interpolation.
        accept = a & b & ((past - future).abs().amax(1) <= 5)
        accept &= (candidate - old[t, y, x]).abs().mean(1) >= 12
        idx = accept.numpy()
        out[t, y[idx], x[idx]] = candidate[accept].round().byte().numpy()
    return out
