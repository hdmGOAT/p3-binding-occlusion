"""P3 on a recurrent 3D model: CUT3R (continuous 3D perception with a persistent state, 224 / linear checkpoint).

CUT3R sees one frame at a time; everything about the past is in its state (768 tokens x 768). At a hidden frame
the input image is identical between the matched clips (P/Q, X/Y), so any difference in the state, or in the
decoder tokens that read the state for that frame, is carried forward by the recurrence: no frame window.

Features per frame read (after processing that frame): state mean; decoder image tokens at block 6 and 12, pooled
over wall A / wall B / far / all (14 x 14 grid). Frames: vis (mid visible period), tail+0, +6, +12, +18, last.
Analysis: within-scene 2AFC, CV by scene on each set; transfer pair -> cross.

    cd $CUT3R_ROOT && .venv/bin/python $REPO/scripts/probe/pair_cut3r.py   # CUT3R's own environment
"""
import json
import pathlib
import sys
import time

import numpy as np
import torch
from PIL import Image

PROBE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROBE))
from common import CUT3R_ROOT as CUT3R, DATA_ROOT as VJ  # noqa: E402
sys.path[:0] = [str(CUT3R), str(CUT3R / "src")]
import safe_ckpt  # noqa: E402
from add_ckpt_path import add_path_to_dust3r  # noqa: E402

CKPT = CUT3R / "src" / "cut3r_224_linear_4.pth"
add_path_to_dust3r(str(CKPT))
from dust3r.model import ARCroco3DStereo, ARCroco3DStereoConfig  # noqa: E402
from models import pos_embed as _pe  # noqa: E402


def _rope1d(self, tokens, pos1d, cos=None, sin=None):
    # angle = pos * inv_freq computed directly, so negative positions (the pose token sits at -1) work as in the
    # CUDA kernel; the repo's pure-PyTorch fallback indexes a table and asserts on them.
    D = tokens.shape[-1]
    inv = 1.0 / (self.base ** (torch.arange(0, D, 2, device=tokens.device).float() / D))
    f = pos1d.float()[..., None] * inv
    f = torch.cat((f, f), -1).to(tokens.dtype)[:, None]
    return tokens * f.cos() + self.rotate_half(tokens) * f.sin()


_pe.RoPE2D.apply_rope1d = _rope1d
_pe.RoPE2D.get_cos_sin = lambda self, *a: (None, None)
from common import wall_tokens  # noqa: E402
from pair_analyze import PALETTE, probe_2afc, fmt  # noqa: E402

SRC = ("state", "dec6", "dec12")
REGIONS = ("A", "B", "far", "all")
G = 14


def build():
    cfg = ARCroco3DStereoConfig(freeze="encoder_and_head", state_size=768, state_pe="2d", pos_embed="RoPE100",
                                rgb_head=True, pose_head=True, img_size=(224, 224), head_type="linear",
                                output_mode="pts3d+pose", depth_mode=("exp", -float("inf"), float("inf")),
                                conf_mode=("exp", 1, float("inf")), pose_mode=("exp", -float("inf"), float("inf")),
                                enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12,
                                dec_num_heads=12, landscape_only=False)
    net = ARCroco3DStereo(cfg)
    sd = safe_ckpt.load(CKPT)["model"]
    print(net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}, strict=False))
    return net.cuda().eval()


def views_of(vdir):
    files = sorted(vdir.glob("rgba_*.png"))
    out = []
    for i, f in enumerate(files):
        im = np.asarray(Image.open(f).convert("RGB").resize((224, 224), Image.BICUBIC), np.float32) / 255.0
        img = torch.from_numpy((im - 0.5) / 0.5).permute(2, 0, 1)[None]
        out.append({"img": img, "ray_map": torch.full((1, 6, 224, 224), torch.nan),
                    "true_shape": torch.tensor([[224, 224]]), "idx": i, "instance": str(i),
                    "camera_pose": torch.eye(4)[None], "img_mask": torch.tensor([True]),
                    "ray_mask": torch.tensor([False]), "update": torch.tensor([True]), "reset": torch.tensor([False])})
    return out


def extract(net, root, vars_, done=None):
    cap = []
    orig = net._recurrent_rollout

    def hooked(*a, **k):
        s, dec = orig(*a, **k)
        cap.append((dec[6][:, 1:].float(), dec[12][:, 1:].float()))
        return s, dec

    net._recurrent_rollout = hooked
    data = dict(done or {})
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists() and d.name not in data)
    clock = time.time()
    for n, d in enumerate(scenes):
        meta = json.loads((d / vars_[0] / "meta.json").read_text())
        p, nf = meta["params"], meta["n_frames"]
        tail = p["tail"]
        T = [tail // 2] + [t for t in (tail, tail + 6, tail + 12, tail + 18) if t < nf - 1] + [nf - 1]
        mA = wall_tokens(p["cA"], p["occ_width"], 224, G).flatten()
        mB = wall_tokens(p["cB"], p["occ_width"], 224, G).flatten()
        near = torch.nn.functional.max_pool2d((mA | mB).float().view(1, 1, G, G), 3, 1, 1).flatten() > 0
        reg = [mA, mB, ~near, torch.ones(G * G, dtype=torch.bool)]
        f = np.zeros((2, len(T), len(SRC), 4, 768), np.float32)
        for vi, v in enumerate(vars_):
            cap.clear()
            views = [{k: (x.cuda() if torch.is_tensor(x) else x) for k, x in vw.items()} for vw in views_of(d / v)]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, states = net(views, ret_state=True)
            for ti, t in enumerate(T):
                f[vi, ti, 0, :] = states[t + 1][0][0].float().mean(0).cpu().numpy()
                for si in (1, 2):
                    tok = cap[t][si - 1][0]
                    for ri, r in enumerate(reg):
                        f[vi, ti, si, ri] = tok[r.cuda()].mean(0).cpu().numpy()
            del views, states
            cap.clear()
            torch.cuda.empty_cache()
        data[d.name] = dict(feats=f, pair=p["pair"], T=T)
        print(f"{root.name} {n + 1}/{len(scenes)} ({(time.time() - clock) / (n + 1):.1f}s/scene)", flush=True)
    net._recurrent_rollout = orig
    return data


def main():
    sets = {"pair": (VJ / "out/pair_v1", ("P", "Q")), "cross": (VJ / "out/cross_v1", ("X", "Y"))}
    F = {}
    net = None
    for k, (root, vars_) in sets.items():
        cache = root / "feats" / "cut3r_224.npz"
        done = np.load(cache, allow_pickle=True)["data"].item() if cache.exists() else {}
        todo = [d for d in (root / "scenes").iterdir() if (d / "DONE").exists() and d.name not in done]
        if not todo:
            F[k] = done
            continue
        net = net or build()
        F[k] = extract(net, root, vars_, done=done)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, data=np.array(F[k], dtype=object))
    del net
    torch.cuda.empty_cache()
    res = {}
    tnames = ["vis", "+0", "+6", "+12", "+18", "last"]
    print("\nCUT3R (recurrent state; hidden frames identical across the pair). 2AFC, chance 50%")
    for k in ("pair", "cross"):
        names = sorted(F[k])
        nT = min(len(F[k][s]["T"]) for s in names)
        pairs = np.array([[PALETTE.index(c) for c in F[k][s]["pair"]] for s in names])
        yA = np.stack([pairs[:, 0], pairs[:, 1]], 1)
        print(f"  {k} set ({len(names)} scenes); frames: vis, then tail+0.. (last {nT - 1} columns)")
        for si, src in enumerate(SRC):
            for ri in ((3,) if si == 0 else (3, 0)):
                row = []
                for ti in range(nT):
                    tt = ti if ti < nT - 1 else -1
                    X = np.stack([F[k][s]["feats"][:, tt, si, ri] for s in names])
                    row.append(probe_2afc(X, None, yA, pairs))
                res[f"{k}_cv_{src}_{REGIONS[ri]}"] = [float(np.nanmean(c)) for c in row]
                print(f"    {src:>6} {REGIONS[ri]:>3}: " + "  ".join(fmt(c) for c in row))
    # transfer pair -> cross, at the last frame (deep in the tail for both sets)
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    print("  transfer pair -> cross (last frame): 2AFC X vs Y")
    for si, src in enumerate(SRC):
        for ri in ((3,) if si == 0 else (3, 0)):
            X = np.concatenate([F["pair"][s]["feats"][:, -1, si, ri] for s in sorted(F["pair"])])
            y = np.concatenate([[PALETTE.index(c) for c in F["pair"][s]["pair"]] for s in sorted(F["pair"])])
            clf = make_pipeline(StandardScaler(), PCA(32), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
            clf.fit(X, y)
            cls = list(clf.classes_)
            c = []
            for s in sorted(F["cross"]):
                c1, c2 = (PALETTE.index(x) for x in F["cross"][s]["pair"])
                L = clf.decision_function(F["cross"][s]["feats"][:, -1, si, ri])
                sc = L[:, cls.index(c1)] - L[:, cls.index(c2)]
                c.append(0.5 if sc[0] == sc[1] else float(sc[0] > sc[1]))
            res[f"transfer_{src}_{REGIONS[ri]}"] = float(np.mean(c))
            print(f"    {src:>6} {REGIONS[ri]:>3}: {fmt(np.array(c))}")
    (VJ / "out/pair_v1/cut3r_224.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
