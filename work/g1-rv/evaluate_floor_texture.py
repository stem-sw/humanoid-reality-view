"""Compare the RGB ground texture with the original map at 24 reserved camera poses."""

from scene import DATA, OUT, VH, VW, model, axes
from splat import Splat
from unittest.mock import patch
from PIL import Image, ImageDraw, ImageFont
import numpy as np, cv2, mujoco as mj, time, json


def fail(*a, **kw):
    raise AssertionError("GT depth requested")


def ssim(a, b):
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype("f")
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype("f")
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    u, v = blur(x), blur(y)
    return float(
        np.mean(
            (
                (2 * u * v + 6.5025)
                * (2 * (blur(x * y) - u * v) + 58.5225)
                / (
                    (u * u + v * v + 6.5025)
                    * (blur(x * x) - u * u + blur(y * y) - v * v + 58.5225)
                )
            )[5:-5, 5:-5]
        )
    )


def evaluate():
    dest = OUT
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
    a = np.load(DATA / "gaussians_living_rgb.npy")
    gpus = [
        Splat(a, spatial=True),
        Splat(a, spatial=True, floor_atlas=DATA / "living_floor_texture.npz"),
    ]
    no = np.full((VH, VW), 1e4, "f")
    scores = []
    selected = []
    rng = np.random.default_rng(411)
    for i in range(24):
        target = np.array([rng.uniform(4.75, 8.05), rng.uniform(0.10, 1.85), 0.55])
        angle = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(1.5, 2.3)
        elevation = rng.uniform(27.0, 65.0)
        offset = np.array([radius * np.cos(angle), radius * np.sin(angle)])
        p = target + [*offset, radius * np.tan(np.deg2rad(elevation))]
        p[0] = max(p[0], 3.05)
        p[1] = min(p[1], 3.65)
        xy = axes(target - p)
        rot = np.column_stack((xy[:3], xy[3:], np.cross(xy[:3], xy[3:])))
        d.mocap_pos[holder] = p
        mj.mju_mat2Quat(d.mocap_quat[holder], rot.ravel())
        mj.mj_forward(m, d)
        r.update_scene(d, camera=cid)
        ref = r.render().copy()
        r.update_scene(d, camera=cid, scene_option=empty)
        bg = r.render().copy()
        imgs = [None, None]
        timings = [[], []]
        for rep in range(7):
            for k in [0, 1] if (i + rep) % 2 == 0 else [1, 0]:
                t = time.perf_counter()
                imgs[k] = gpus[k].draw(p, rot, bg, no)
                if rep:
                    timings[k].append((time.perf_counter() - t) * 1000)
        row = dict(
            view=i,
            position=p.tolist(),
            target=target.tolist(),
            psnr=[cv2.PSNR(ref, img) for img in imgs],
            ssim=[ssim(ref, img) for img in imgs],
            ms=[float(np.median(x)) for x in timings],
        )
        scores.append(row)
        if i in (0, 7, 14):
            selected.append(np.hstack([*imgs, ref]))

    rows = [
        cv2.resize(x, (3 * 480, 270), interpolation=cv2.INTER_AREA) for x in selected
    ]
    width = 1440
    canvas = Image.new("RGB", (width, len(rows) * 270 + 55), "#182632")
    dr = ImageDraw.Draw(canvas)
    f = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 24)
    for j, n in enumerate(
        ("기존  |  RGB 스플랫", "개선  |  RGB 바닥 텍스처", "평가용 정답 RGB")
    ):
        dr.text((480 * j + 16, 8), n, font=f, fill="white")
    for j, row in enumerate(rows):
        canvas.paste(Image.fromarray(row), (0, 55 + 270 * j))
    canvas.save(dest / "living_floor_quality.jpg", quality=93)
    summary = {
        k: np.mean([s[k] for s in scores], axis=0).tolist()
        for k in ("psnr", "ssim", "ms")
    }
    print(
        summary,
        "views improved",
        sum(s["psnr"][1] > s["psnr"][0] for s in scores),
        flush=True,
    )
    (dest / "living_floor_quality.json").write_text(
        json.dumps(dict(summary=summary, views=scores), indent=2)
    )
    r.close()
    for g in gpus:
        g.context.free()


if __name__ == "__main__":
    with patch.object(mj.Renderer, "enable_depth_rendering", fail):
        evaluate()
