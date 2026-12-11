"""Fuse RGB-estimated disparities into a local signed-distance field for each object."""

from itertools import product
from pathlib import Path
import time
import cv2
import numpy as np
from object_survey import REGIONS

DATA = Path(__file__).resolve().parent
STEP = 0.007
BAND = 0.045


def stereo(minimum):
    return cv2.StereoSGBM_create(
        minDisparity=minimum,
        numDisparities=96,
        blockSize=5,
        P1=8 * 3 * 25,
        P2=32 * 3 * 25,
        uniquenessRatio=6,
        speckleWindowSize=36,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def project(points, origin, rotation, focal, width, height):
    rel = (points - origin) @ rotation
    z = -rel[:, 2]
    den = np.maximum(z, 0.001)
    x = np.rint(width / 2 - 0.5 + focal * rel[:, 0] / den).astype(int)
    y = np.rint(height / 2 - 0.5 - focal * rel[:, 1] / den).astype(int)
    idx = np.flatnonzero((z > 0.23) & (x >= 0) & (x < width) & (y >= 0) & (y < height))
    return idx, x[idx], y[idx], z[idx]


def surface(field, counts, low, step=STEP):
    # One surface sample per cell, interpolated along its sign-changing edges.
    shape = tuple(n - 1 for n in field.shape)
    accum = np.zeros((*shape, 3), "f")
    hits = np.zeros(shape, np.uint8)
    for corner in product((0, 1), repeat=3):
        for axis in range(3):
            if corner[axis]:
                continue
            end = list(corner)
            end[axis] = 1

            def view(delta):
                return tuple(slice(k, k + n) for k, n in zip(delta, shape))

            a, b = view(corner), view(end)
            crossing = (
                (counts[a] >= 2) & (counts[b] >= 2) & ((field[a] < 0) != (field[b] < 0))
            )
            loc = np.where(crossing)
            if not loc[0].size:
                continue
            frac = field[a][loc] / (field[a][loc] - field[b][loc])
            accum[loc] += np.asarray(corner, "f")
            accum[loc + (axis,)] += frac
            hits[loc] += 1
    loc = np.where(hits > 0)
    pos = (np.column_stack(loc) + accum[loc] / hits[loc][:, None]) * step + low
    grad = np.column_stack([g[loc] for g in np.gradient(field)])
    grad /= np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1.0e-6)
    return pos.astype("f"), grad


def reconstruct(name, *, region=None, directory=DATA / "object_surveys", step=STEP):
    low, high = np.asarray(REGIONS[name] if region is None else region, dtype="f")
    shape = np.ceil((high - low) / step).astype(int) + 1
    xyz = np.moveaxis(np.indices(shape, dtype="f"), 0, -1).reshape(-1, 3) * step + low
    with np.load(directory / f"{name}.npz") as s:
        frames = s["rgb"]
        origins = s["origins"].astype("f")
        rot = s["rotations"].astype("f")
        focal = float(s["focal"])
        fb = focal * float(s["baseline"])
    h, w = frames.shape[2:4]
    xx = np.arange(w)[None, :]
    yy = np.arange(h)[:, None]
    forward, back = stereo(0), stereo(-96)
    values = np.zeros(len(xyz), "f")
    counts = np.zeros(len(xyz), np.int16)
    depths = []
    for (left, right), origin, basis in zip(frames, origins, rot):
        disp = forward.compute(left, right).astype("f") / 16
        rev = back.compute(right, left).astype("f") / 16
        x2 = np.rint(xx - disp).astype(int)
        good = (
            (disp > 2)
            & (x2 >= 0)
            & (x2 < w)
            & (abs(disp + rev[yy, x2.clip(0, w - 1)]) <= 0.75)
        )
        depth = np.where(good, fb / np.maximum(disp, 1), 0).astype("f")
        depths.append(depth)
        idx, x, y, z = project(xyz, origin, basis, focal, w, h)
        obs = depth[y, x]
        delta = obs - z
        use = (obs > 0) & (delta >= -BAND)
        ids = idx[use]
        values[ids] += np.minimum(delta[use] / BAND, 1.0)
        counts[ids] += 1
    field = (values / np.maximum(counts, 1)).reshape(shape)
    pos, normals = surface(field, counts.reshape(shape), low, step)
    samples = np.full((len(pos), len(frames), 3), np.nan, "f")
    for j, ((left, _), depth, origin, basis) in enumerate(
        zip(frames, depths, origins, rot)
    ):
        idx, x, y, z = project(pos, origin, basis, focal, w, h)
        ok = abs(depth[y, x] - z) < BAND
        samples[idx[ok], j] = left[y[ok], x[ok]]
    keep = np.isfinite(samples[:, :, 0]).sum(axis=1) >= 2
    color = np.nanmedian(samples[keep], axis=1) / 255.0
    print(name, len(frames), "pairs", len(color), "points", flush=True)
    return np.column_stack((pos[keep], color, normals[keep])).astype("f")


if __name__ == "__main__":
    cv2.setNumThreads(4)
    start = time.perf_counter()
    objects = [reconstruct(name) for name in REGIONS]
    base = np.load(DATA / "gaussians_living_rgb.npy")
    keep = np.ones(len(base), bool)
    for low, high in REGIONS.values():
        keep &= ~np.all((base[:, :3] >= low) & (base[:, :3] <= high), axis=1)
    coarse = base[keep]
    # The renderer uses the split index to choose the footprint for each map resolution.
    np.savez_compressed(
        DATA / "living_object_details.npz",
        points=np.concatenate([coarse, *objects]),
        coarse_count=len(coarse),
    )
    print("total", time.perf_counter() - start, flush=True)
