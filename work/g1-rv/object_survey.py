"""Close stereo survey of three static objects, with manually chosen survey volumes."""

import numpy as np

# These boxes guide survey framing and crop the point map. They do not supply object surfaces.
REGIONS = {
    "table": ([5.51, 1.93, 0.055], [6.58, 2.89, 0.90]),
    "toys": ([7.06, 1.08, 0.045], [7.84, 1.91, 0.62]),
    "sofa": ([5.16, 3.05, 0.055], [7.57, 3.99, 1.35]),
}


def survey_poses(name):
    low, high = np.asarray(REGIONS[name])
    center = (low + high) / 2
    offsets = [-0.60, 0.08, 0.65] if name == "sofa" else [0.0]
    for offset in offsets:
        target = center.copy()
        target[0] += offset
        for height in (0.38, 0.95, 1.65):
            for angle in np.arange(0, 360, 30):
                a = np.deg2rad(angle + height * 9)
                radius = 1.05 if name == "toys" else 1.48
                origin = target + [radius * np.cos(a), radius * np.sin(a), 0]
                origin[2] = height
                if origin[1] > 3.79 or origin[0] < 2.85:
                    continue
                yield origin, target - origin
