"""Render one cross-pairing scene for P3b (tracking a bound object through occlusion; Kubric Docker image).

Two identical walls, A (left) and B (right). Ball 1 (colour c1) rolls in from the left edge; ball 2 (colour c2) rolls
in from the right edge, starting later. In both variants each colour enters from the same side; they differ only in
where each ball ends up:

    X   ball 1 slows and rests behind A (the near wall); ball 2 rests behind B
    Y   ball 1 passes behind A, crosses the visible gap and rests behind B; ball 2 passes behind B, crosses the gap
        and rests behind A (after ball 1 is hidden, so the two are never visible together in the gap)

From `tail` on, X and Y are pixel-identical (both balls hidden; balls are camera-only). Memory of which colour
entered on which side is the same in X and Y; only a memory that follows each ball through occlusion to where it
now is can tell "c1 behind A" (X) from "c2 behind A" (Y). Which colour enters on the left alternates with the seed.

    docker run --rm -u $(id -u):$(id -g) -v "$PWD:/kubric" kubricdockerhub/kubruntu \
      python3 scripts/kubric/pair_cross_scene.py --out out/cross_sample --seed 1000
"""
import argparse
import itertools
import json
import pathlib

import numpy as np

import geometry

Y_OBJ, CAM, K = geometry.Y_OBJ, geometry.CAM, geometry.K
WALL_Z, WALL_HALF_H = 0.75, 0.75
PALETTE = dict(red=0.0, yellow=0.14, green=0.36, blue=0.62)
PAIRS = list(itertools.combinations(PALETTE, 2))  # 6 unordered colour pairs
VARIANTS = ("X", "Y")


def ball_x(x0, v0, a, n):
    """x per frame (1-based frame f at t = f - 1), constant deceleration a > 0 until rest, then still."""
    t = np.arange(n, dtype=float)
    tt = np.minimum(t, abs(v0) / a)
    return x0 + v0 * tt - np.sign(v0) * 0.5 * a * tt ** 2


def hidden(x, c, half, r):
    return np.abs(x - c) + r <= half - 0.04  # margin: perspective lets a sliver show at the exact edge


def visible(x, cs, half, r):
    xv = geometry._x_view(r) - 0.02
    clear = np.all([np.abs(x - c) - r >= half + 0.02 for c in cs], axis=0)
    return clear & (np.abs(x) + r <= xv)


def sample_params(args, rng, tries=200000):
    n = args.n_frames
    for _ in range(tries):
        r = float(rng.uniform(0.22, 0.30))
        w = float(rng.uniform(1.0, 1.4))
        half = K * w / 2
        xv = geometry._x_view(r) - 0.02
        gap = float(rng.uniform(2 * r + 0.6, 2 * r + 1.1))
        c = (gap / 2 + half) / K
        if K * c + half + 2 * r + 0.3 > xv:
            continue
        cw = dict(A=-K * c, B=K * c)
        margin = half - r - 0.08
        if margin <= 0:
            continue
        xs = {"X": {}, "Y": {}}
        start = dict(L=0, R=int(rng.integers(args.min_offset, args.max_offset + 1)))
        for side, sgn, near, far in (("L", -1, "A", "B"), ("R", 1, "B", "A")):
            x0 = sgn * (xv + r + 0.05)  # just outside the view: rolls in
            s_far = cw[far] + float(rng.uniform(-margin, margin))
            t_far = float(rng.uniform(16, 30))
            v0 = 2 * (s_far - x0) / t_far
            s_near = cw[near] + float(rng.uniform(-margin, margin))
            t_near = 2 * (s_near - x0) / v0
            if t_near <= 4:
                break
            for v, a_ in (("X", abs(v0) / t_near), ("Y", abs(v0) / t_far)):
                x = ball_x(x0, v0, a_, n - start[side])
                xs[v][side] = np.concatenate([np.full(start[side], x0), x])
        else:
            ok = True
            for v in ("X", "Y"):
                hid = {s: hidden(xs[v][s], cw["A"], half, r) | hidden(xs[v][s], cw["B"], half, r) for s in "LR"}
                vis = {s: visible(xs[v][s], (cw["A"], cw["B"]), half, r) for s in "LR"}
                for s, near, far in (("L", "A", "B"), ("R", "B", "A")):
                    f0 = start[s]
                    first_hid = np.flatnonzero(hid[s])[0] if hid[s].any() else n
                    if vis[s][f0:first_hid].sum() < args.min_visible:
                        ok = False
                    end_wall = near if v == "X" else far
                    last_seen = np.flatnonzero(~hid[s])[-1]
                    if not hidden(xs[v][s], cw[end_wall], half, r)[last_seen + 1:].all():
                        ok = False
                    if v == "Y":
                        hn = hidden(xs[v][s], cw[near], half, r)
                        after = np.arange(n) > (np.flatnonzero(hn)[-1] if hn.any() else n)
                        if hn.sum() < args.min_hidden or (vis[s] & after).sum() < args.min_gap:
                            ok = False
                # never both in view and close together (same depth: they would overlap)
                inview = {s: (~hid[s]) & (np.abs(xs[v][s]) - r <= xv + 0.02) for s in "LR"}
                both = inview["L"] & inview["R"]
                if (both & (np.abs(xs[v]["L"] - xs[v]["R"]) < 2 * r + 0.15)).any():
                    ok = False
            if not ok:
                continue
            last = max(int(np.flatnonzero(~(hidden(xs[v][s], cw["A"], half, r) | hidden(xs[v][s], cw["B"], half, r)))[-1])
                       for v in ("X", "Y") for s in "LR")
            tail = last + 2
            if n - tail + 1 < args.min_tail:
                continue
            pair = PAIRS[(args.seed % 100000) % len(PAIRS)]
            if (args.seed % 100000) // len(PAIRS) % 2:
                pair = pair[::-1]
            p = dict(radius=r, occ_width=w, cA=-c, cB=c, gap=gap, start=start, tail=tail,
                     occ_hue=float(rng.uniform(0, 1)), pair=list(pair), entry=dict(L=pair[0], R=pair[1]),
                     behind=dict(X=dict(A=pair[0], B=pair[1]), Y=dict(A=pair[1], B=pair[0])))
            return p, xs
    raise RuntimeError("no valid parameters")


def render(args, p, xs, variant, out):
    import kubric as kb
    from kubric.renderer.blender import Blender
    from scene_utils import add_walls, camera_only, matte
    out.mkdir(parents=True, exist_ok=True)
    n = args.n_frames
    scene = kb.Scene(resolution=(args.res, args.res), frame_start=1, frame_end=n, frame_rate=24)
    renderer = Blender(scene, samples_per_pixel=args.spp, use_denoising=True)
    scene += kb.Cube(name="floor", scale=(8, 8, 0.05), position=(0, 0, -0.05), static=True,
                     material=matte(kb.Color(0.55, 0.55, 0.52)))
    scene += kb.Cube(name="backwall", scale=(8, 0.05, 4), position=(0, 4, 4), static=True,
                     material=matte(kb.Color(0.70, 0.72, 0.75)))
    add_walls(scene, p, n, WALL_Z, WALL_HALF_H, p.get("reveal", 0))
    scene += kb.DirectionalLight(name="sun", position=(-2, -3, 6), look_at=(0, 0, 0), intensity=2.0)
    scene.ambient_illumination = kb.Color(0.35, 0.35, 0.35)
    scene.camera = kb.PerspectiveCamera(name="camera", position=CAM, look_at=geometry.LOOK_AT,
                                        focal_length=geometry.FOCAL, sensor_width=geometry.SENSOR)
    r = p["radius"]
    objs = []
    for side in ("L", "R"):
        col = p["entry"][side]
        o = kb.Sphere(name=f"ball{side}", scale=r, position=(float(xs[variant][side][0]), Y_OBJ, r),
                      material=matte(kb.Color.from_hsv(PALETTE[col], 0.85, 0.9)))
        scene += o
        for f in range(1, n + 1):
            o.position = (float(xs[variant][side][f - 1]), Y_OBJ, r)
            o.keyframe_insert("position", f)
        objs.append(o)
    for o in objs:
        camera_only(o, renderer)
    data = renderer.render(frames=list(range(1, n + 1)), return_layers=("rgba", "segmentation"))
    seg = kb.adjust_segmentation_idxs(data["segmentation"], scene.assets, objs)[..., 0]
    for k in range(n):
        kb.write_png(data["rgba"][k], out / f"rgba_{k:05d}.png")
    np.save(out / "seg.npy", seg.astype(np.uint8))
    return [dict(id=f"{side}:{p['entry'][side]}:{variant}", side=side, colour=p["entry"][side],
                 x=xs[variant][side].tolist(), shown=[True] * n, present=True,
                 visible_px=[int((seg[k] == i + 1).sum()) for k in range(n)]) for i, side in enumerate(("L", "R"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--n_frames", type=int, default=64)
    ap.add_argument("--duration", type=int, default=10, help="min_tail: frames at the end with both balls hidden")
    ap.add_argument("--gap", type=int, default=0, help="unused (build-driver compatibility)")
    ap.add_argument("--min_visible", type=int, default=3)
    ap.add_argument("--min_hidden", type=int, default=2, help="Y: frames fully behind the near wall")
    ap.add_argument("--min_gap", type=int, default=3, help="Y: frames fully visible in the gap")
    ap.add_argument("--min_offset", type=int, default=4, help="ball 2 starts this many frames after ball 1, at least")
    ap.add_argument("--max_offset", type=int, default=20)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--reveal_hold", type=int, default=0,
                    help="> 0: both walls fall this many frames after both balls are hidden (reveal test)")
    ap.add_argument("--reveal_after", type=int, default=24, help="frames rendered from the first moving wall frame")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    args.min_tail = args.duration
    p, xs = sample_params(args, np.random.default_rng(args.seed))
    if args.reveal_hold > 0:  # same scene as without the reveal (parameters sampled for the base clip length)
        from geometry import extend_at_rest
        p["reveal"] = p["tail"] + args.reveal_hold  # 1-based first frame the walls move
        args.n_frames = p["reveal"] - 1 + args.reveal_after
        xs = {v: {k: extend_at_rest(x, args.n_frames) for k, x in d.items()} for v, d in xs.items()}
    if args.dry:
        print(json.dumps(p, indent=1))
        return
    root = pathlib.Path(args.out)
    ok = True
    for v in VARIANTS:
        balls = render(args, p, xs, v, root / v)
        for b in balls:
            px = b["visible_px"]
            ok &= max(px[p["tail"] - 1: p.get("reveal", len(px) + 1) - 1]) == 0 and max(px) > 0
            if p.get("reveal"):  # fully revealed once the walls lie flat
                ok &= min(px[p["reveal"] + 16:]) > 0
        meta = dict(variant=v, seed=args.seed, n_frames=args.n_frames, res=args.res, params=p, balls=balls, n_present=2)
        (root / v / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{v}: rendered", flush=True)
    print(f"accepted={ok}", flush=True)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
