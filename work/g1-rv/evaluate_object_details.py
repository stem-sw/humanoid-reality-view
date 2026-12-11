"""Compare static-object reconstructions at held-out viewpoints with the same floor."""

import json
import time
from unittest.mock import patch

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_floor_texture import fail
from object_survey import REGIONS
from scene import DATA, OUT, VH, VW, axes, model
from splat import Splat


def object_mask(name, model, segmentation):
    names = [model.geom(i).name.lower() for i in range(model.ngeom)]
    prefixes = {
        "table": ("delivery table", "round table", "cup drop"),
        "sofa": ("sofa ", "throw pillow"),
    }
    ids = [
        i
        for i, n in enumerate(names)
        if ("toddler" in n if name == "toys" else n.startswith(prefixes[name]))
    ]
    mask = (segmentation[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)) & np.isin(
        segmentation[:, :, 0], ids
    )
    # Remove isolated label speckles on anti-aliased background edges.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("B"))
    keep = stats[:, cv2.CC_STAT_AREA] >= 8
    keep[0] = False
    return keep[labels]


def edges(im):
    return cv2.Canny(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 45, 100) != 0


def scores(ref, im, mask):
    band = cv2.dilate(mask.astype("B"), np.ones((7, 7), "B")) != 0
    a, b = edges(ref) & band, edges(im) & band

    def match(x, y):
        dist = cv2.distanceTransform(
            (~y).astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        return np.count_nonzero(x & (dist <= 2)) / max(1, x.sum())

    precision, recall = match(b, a), match(a, b)
    mse = np.mean((ref[mask].astype(float) - im[mask]) ** 2)
    return [
        2 * precision * recall / max(precision + recall, 1e-9),
        10 * np.log10(255**2 / max(mse, 1e-9)),
    ]


def plot(rows):
    font = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 23
    )
    canvas = Image.new("RGB", (1212, 792), "#1a2832")
    pen = ImageDraw.Draw(canvas)
    for j, title in enumerate(("기존 복원", "사물 정밀 복원", "평가용 정답 화면")):
        pen.text((12 + 404 * j, 4), title, font=font, fill="white")
    for i, (name, images) in enumerate(rows):
        y = 44 + i * 248
        pen.text(
            (12, y),
            {"toys": "장난감 블록", "sofa": "소파", "table": "원형 테이블"}[name],
            font=font,
            fill="white",
        )
        for j, im in enumerate(images):
            pic = Image.fromarray(im)
            scale = min(398 / pic.width, 208 / pic.height)
            pic = pic.resize(
                (round(scale * pic.width), round(scale * pic.height)),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(
                pic,
                (404 * j + (404 - pic.width) // 2, y + 34 + (208 - pic.height) // 2),
            )
    canvas.save(OUT / "living_object_detail_comparison.jpg", quality=94)


def evaluate():
    cv2.setNumThreads(4)
    m = model(living=True)
    d = mj.MjData(m)
    d.qpos[:3] = [0, 0, -8]
    cid = m.camera("external").id
    holder = m.body("observer").mocapid[0]
    m.cam_fovy[cid] = 43
    r = mj.Renderer(m, VH, VW)
    empty = mj.MjvOption()
    empty.geomgroup[:] = 0
    empty.sitegroup[:] = 0
    floor = DATA / "living_floor_texture.npz"
    bundle = np.load(DATA / "living_object_details.npz")
    gpus = [
        Splat(
            np.load(DATA / "gaussians_living_rgb.npy"), spatial=True, floor_atlas=floor
        ),
        Splat(
            bundle["points"],
            spatial=True,
            floor_atlas=floor,
            detail_start=int(bundle["coarse_count"]),
        ),
    ]
    no = np.full((VH, VW), 1e4, "f")
    rows = []
    results = []
    for name, (low, high) in REGIONS.items():
        target = (np.array(low) + high) / 2
        angles = (
            [-160, -137, -115, -90, -65, -38]
            if name == "sofa"
            else [-129, -82, -46, -15, 41, 158]
        )
        for idx, angle in enumerate(angles):
            rad = np.deg2rad(angle)
            radius = (2.8 if name == "sofa" else 2.1) + 0.1 * (idx % 3)
            p = target + [radius * np.cos(rad), radius * np.sin(rad), 0]
            p[1] = min(p[1], 3.77)
            p[2] = [1.55, 2.15, 1.72, 2.45, 1.9, 2.05][idx]
            basis = axes(target - p)
            rot = np.column_stack(
                (basis[:3], basis[3:], np.cross(basis[:3], basis[3:]))
            )
            d.mocap_pos[holder] = p
            mj.mju_mat2Quat(d.mocap_quat[holder], rot.ravel())
            mj.mj_forward(m, d)
            r.update_scene(d, camera=cid)
            ref = r.render().copy()
            r.enable_segmentation_rendering()
            r.update_scene(d, camera=cid)
            # Reflections and shadows on the floor are outside the visible object.
            saved_flags = r.scene.flags.copy()
            r.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
            r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            mask = object_mask(name, m, r.render())
            r.scene.flags[:] = saved_flags
            r.disable_segmentation_rendering()
            r.update_scene(d, camera=cid, scene_option=empty)
            bg = r.render().copy()
            frames = [None, None]
            ms = [[], []]
            for rep in range(4):
                for k in [0, 1] if (idx + rep) % 2 else [1, 0]:
                    t = time.perf_counter()
                    frames[k] = gpus[k].draw(p, rot, bg, no)
                    if rep:
                        ms[k].append((time.perf_counter() - t) * 1000)
            assert mask.sum() > 100
            results.append(
                dict(
                    name=name,
                    view=idx,
                    angle=angle,
                    position=p.tolist(),
                    object_pixels=int(mask.sum()),
                    edge_f1_psnr=[scores(ref, im, mask) for im in frames],
                    ms=np.median(ms, axis=1).tolist(),
                )
            )
            if idx == 2:
                y, x = np.where(mask)
                region = np.s_[
                    max(0, y.min() - 10) : y.max() + 11,
                    max(0, x.min() - 10) : x.max() + 11,
                ]
                rows.append((name, [im[region] for im in [*frames, ref]]))
    plot(rows)
    summary = {
        n: np.mean(
            [v["edge_f1_psnr"] for v in results if v["name"] == n], axis=0
        ).tolist()
        for n in REGIONS
    }
    summary["render_ms"] = np.mean([v["ms"] for v in results], axis=0).tolist()
    print(summary, flush=True)
    (OUT / "living_object_detail_metrics.json").write_text(
        json.dumps(dict(summary=summary, views=results), indent=2)
    )
    r.close()
    for gpu in gpus:
        gpu.context.free()


if __name__ == "__main__":
    with patch.object(mj.Renderer, "enable_depth_rendering", fail):
        evaluate()
