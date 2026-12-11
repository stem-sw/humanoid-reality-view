"""Capture parallel RGB survey views at known poses. No depth or labels are recorded."""
from argparse import ArgumentParser
from pathlib import Path

import mujoco as mj
import numpy as np

from living_room import survey
from scene import axes, model


def capture(destination, poses=None, fovy=72., baseline=.20):
    world = model(living=True)
    data = mj.MjData(world)
    camera = world.camera("external").id
    world.cam_fovy[camera] = fovy
    holder = world.body("observer").mocapid[0]
    data.qpos[:3] = [0, 0, -8]
    width, height = 640, 360
    focal = 0.5 * height / np.tan(np.deg2rad(fovy / 2))
    images, origins, rotations = [], [], []
    with mj.Renderer(world, height=height, width=width) as renderer:
        for center, direction in (survey() if poses is None else poses):
            basis = axes(direction)
            right, up = basis[:3], basis[3:]
            rotation = np.column_stack((right, up, np.cross(right, up)))
            center = np.asarray(center)
            pair = []
            quat = np.empty(4)
            mj.mju_mat2Quat(quat, rotation.ravel())
            for position in [center, center + baseline * right]:
                data.mocap_pos[holder] = position
                data.mocap_quat[holder] = quat
                mj.mj_forward(world, data)
                renderer.update_scene(data, camera=camera)
                pair.append(renderer.render().copy())
            images.append(pair)
            origins.append(center)
            rotations.append(rotation)
    np.savez(destination, rgb=images, origins=origins, rotations=rotations,
             focal=focal, baseline=baseline)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--object", choices=("table", "toys", "sofa"))
    args = parser.parse_args()
    if args.object:
        from object_survey import survey_poses
        capture(args.destination, survey_poses(args.object), fovy=52., baseline=.11)
    else:
        capture(args.destination)
