"""Bake the dominant floor of the stereo map using only the calibrated RGB survey."""

from pathlib import Path
import time

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent
SPACING = 0.014


def floor_grid(points):
    z = points[:, 2]
    counts, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.03, 0.03))
    peak = edges[counts.argmax()] + 0.015
    support = points[np.abs(z - peak) < 0.065]
    height = float(np.median(support[:, 2]))
    first = support[:, :2].min(axis=0) - 0.05
    coords = np.rint((support[:, :2] - first) / SPACING).astype(int)
    width, rows = coords.max(axis=0) + 5
    covered = np.zeros((rows, width), np.uint8)
    covered[coords[:, 1], coords[:, 0]] = 1
    distances = cv2.distanceTransform(1 - covered, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    iy, ix = np.where(distances < 0.22 / SPACING)
    xyz = np.column_stack(
        (first[0] + SPACING * ix, first[1] + SPACING * iy, np.full(len(ix), height))
    ).astype("f")
    atlas = np.zeros((rows, width, 4), np.uint8)
    return height, first, xyz, iy, ix, atlas


def project(points, origin, basis, focal, width, height):
    rel = (points - origin) @ basis
    depth = -rel[:, 2]
    den = np.maximum(0.01, depth)
    return (
        width * 0.5 - 0.5 + focal * rel[:, 0] / den,
        height * 0.5 - 0.5 - focal * rel[:, 1] / den,
        depth,
    )


def sample_rgb(frame, px, py):
    x, y = px.astype(int), py.astype(int)
    dx, dy = (px - x)[:, None], (py - y)[:, None]
    upper = (1 - dx) * frame[y, x] + dx * frame[y, x + 1]
    lower = (1 - dx) * frame[y + 1, x] + dx * frame[y + 1, x + 1]
    return np.rint((1 - dy) * upper + dy * lower).astype(np.uint8)


def bake(points, frames, origins, rotations, focal):
    plane, first, xyz, iy, ix, atlas = floor_grid(points)
    height, width = frames.shape[1:3]
    # Depth for visibility comes exclusively from the reconstructed RGB point map.
    obstacles = points[points[:, 2] > plane + 0.14, :3]
    colors = np.zeros((len(xyz), 8, 3), np.uint8)
    weights = np.zeros((len(xyz), 8), "f")
    probes = []
    for frame, origin, basis in zip(frames, origins.astype("f"), rotations.astype("f")):
        x, y, z = project(obstacles, origin, basis, focal, width, height)
        on = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1) & (z > 0.15)
        obstacle_z = np.full((height, width), 100.0, "f")
        np.minimum.at(
            obstacle_z, (np.rint(y[on]).astype(int), np.rint(x[on]).astype(int)), z[on]
        )
        obstacle_z = cv2.erode(obstacle_z, np.ones((5, 5), np.uint8))
        x, y, z = project(xyz, origin, basis, focal, width, height)
        ids = np.flatnonzero(
            (x >= 1) & (x < width - 2) & (y >= 1) & (y < height - 2) & (z > 0.25)
        )
        nearest = obstacle_z[np.rint(y[ids]).astype(int), np.rint(x[ids]).astype(int)]
        ids = ids[z[ids] < nearest + 0.09 + 0.005 * z[ids] ** 2]
        distance = np.linalg.norm(xyz[ids] - origin, axis=1)
        tilt = float(basis[2, 2])
        rank = (
            (0.05 + max(0.0, tilt) ** 5)
            * (origin[2] - plane)
            / np.maximum(distance**3, 0.01)
        )
        probe = ids[::24]
        probes.append(
            (
                tilt,
                probe,
                frame[np.rint(y[probe]).astype(int), np.rint(x[probe]).astype(int)],
            )
        )
        slot = np.argmin(weights[ids], axis=1)
        keep = rank > weights[ids, slot]
        ids, slot = ids[keep], slot[keep]
        colors[ids, slot] = sample_rgb(frame, x[ids], y[ids])
        weights[ids, slot] = rank[keep]

    keep = (weights > 0).sum(axis=1) >= 2
    colors = colors[keep].astype("f")
    weights = weights[keep]
    median = np.nanmedian(np.where(weights[:, :, None] > 0, colors, np.nan), axis=1)
    deviation = np.abs(colors - median[:, None]).mean(axis=2)
    weights *= np.exp(-deviation / 10)
    rgb = (colors * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
    atlas[iy[keep], ix[keep], :3] = np.rint(rgb).astype(np.uint8)
    atlas[iy[keep], ix[keep], 3] = 255

    # Calibrate the change in floor brightness between the two survey inclinations.
    gains = []
    for tilt, probe, observed in probes:
        base = atlas[iy[probe], ix[probe], :3].astype("f")
        observed = observed.astype("f")
        gain = (observed.sum(axis=1) + 1) / (base.sum(axis=1) + 1)
        consistent = (base.min(axis=1) > 20) & (gain > 0.55) & (gain < 1.45)
        consistent &= np.max(abs(base * gain[:, None] - observed), axis=1) < 5
        if consistent.sum() > 30:
            gains.append((round(tilt, 2), np.median(gain[consistent])))
    gains = np.asarray(gains)
    low, high = gains[:, 0].min(), gains[:, 0].max()
    exposure = [
        low,
        high,
        np.median(gains[gains[:, 0] == low, 1]),
        np.median(gains[gains[:, 0] == high, 1]),
    ]
    return dict(rgba=atlas, origin=first, step=SPACING, plane=plane, exposure=exposure)


if __name__ == "__main__":
    start = time.perf_counter()
    points = np.load(DATA / "gaussians_living_rgb.npy")
    with np.load(DATA / "living_stereo_rgb_pairs.npz") as survey:
        texture = bake(
            points,
            survey["rgb"][:, 0],
            survey["origins"],
            survey["rotations"],
            float(survey["focal"]),
        )
    np.savez_compressed(DATA / "living_floor_texture.npz", **texture)
    print(
        f"Floor texture {texture['rgba'].shape[:2]}, {time.perf_counter() - start:.2f} seconds"
    )
