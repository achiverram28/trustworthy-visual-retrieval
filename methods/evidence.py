"""Standalone NumPy reference for equal-area region selection on a regular patch grid."""
import numpy as np


def overlap(n_patches, cells):
    """Fraction of each patch's 1-D extent overlapping each grid cell."""
    a = np.arange(n_patches)[:, None] / n_patches
    b = np.arange(cells)[None, :] / cells
    width = np.minimum(a + 1 / n_patches, b + 1 / cells) - np.maximum(a, b)
    return width.clip(min=0) * n_patches


def region_masks(sim, meta, seed=0, grid=40, budget=.20):
    """Use row-major patches. Return flattened cell IDs with deterministic tie breaks.

    A reference for new arrays. Exact archived masks depend on per-case seeds and
    floating-point tie handling in the original run.
    """
    sim = np.asarray(sim, float)
    h, w = meta["grid_h"], meta["grid_w"]
    vis = np.asarray(meta["visual_rows"], int)
    if len(vis) != h*w or len(np.unique(vis)) != h*w or not np.isfinite(sim).all():
        raise ValueError("Invalid visual grid or similarities")
    if not 0 < budget <= 1 or grid < 1:
        raise ValueError("Invalid area budget")
    y, x = overlap(h, grid), overlap(w, grid)
    count = int(np.ceil(grid**2 * budget))
    tie = np.random.default_rng(seed).permutation(grid**2)
    def project(values):
        patch = values[vis].reshape(h, w)
        return (y.T @ patch @ x).ravel()
    def select(mass):
        return np.lexsort((tie, -mass))[:count]
    winners = project(np.bincount(sim.argmax(1), minlength=sim.shape[1]))
    scale = np.maximum(sim.std(1, keepdims=True), 1e-12)
    standardized = (sim - sim.mean(1, keepdims=True))/scale
    top = np.argsort(-sim, axis=1, kind="stable")[:, :5]
    z = np.take_along_axis(standardized, top, axis=1)
    weight = np.exp(z-z.max(1, keepdims=True))
    weight /= weight.sum(1, keepdims=True)
    pooled = np.bincount(top.ravel(), weights=weight.ravel(), minlength=sim.shape[1])
    base = select(winners)
    seeds = base[winners[base] > 0]
    if len(seeds):
        coords = np.column_stack(np.unravel_index(np.arange(grid**2), (grid, grid)))
        distance = np.min(((coords[:, None] - coords[seeds])**2).sum(2), axis=1)
        spatial = select(-distance)
    else:
        spatial = base.copy()
    return dict(winner=base, top5=select(project(pooled)), spatial_expansion=spatial)
