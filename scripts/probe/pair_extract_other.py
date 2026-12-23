"""Non-JEPA encoders on the P3 colour-pairing set, in pair_extract.py's format (encoder only; no predictor, no E2).

  videomae   MCG-NJU/videomae-large (self-supervised pixel reconstruction, Kinetics; no fine-tuning). Native input:
             16 frames at stride 4 (a 61-frame span), 224 px, tubelets of 2 sampled frames. Past-only: the window
             ends at frame e = 2t + 1 (the last frame of V-JEPA tubelet t) and covers frames e-60 .. e (earlier
             indices clamp to frame 0). Read the last temporal slice. Its tubelet holds frames e-4 and e, so a tail
             read needs e-4 >= the first hidden frame: earlier tail tubelets are dropped.
  dinov2     facebook/dinov2-large on frame e alone (an image model: no memory). Once the balls are hidden, P and Q
             frames are pixel-identical, so tail features are identical and the probe is at chance by construction;
             the visible tubelet is the positive control (binding at a moment, P3a).

    python scripts/probe/pair_extract_other.py out/pair_v1 --model videomae
    python scripts/probe/pair_extract_other.py out/pair_v1 --model dinov2
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from common import load_video  # noqa: E402
from common import wall_tokens  # noqa: E402

VARS = ("P", "Q")
REGIONS = ("A", "B", "far", "all")
HF = dict(videomae="MCG-NJU/videomae-large", dinov2="facebook/dinov2-large")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", choices=list(HF), required=True)
    ap.add_argument("--vars", default="P,Q")
    a = ap.parse_args()
    vdir = dict(zip(VARS, a.vars.split(",")))
    root = pathlib.Path(a.root)
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    if a.model == "videomae":
        from transformers import VideoMAEModel
        net = VideoMAEModel.from_pretrained(HF[a.model], torch_dtype=torch.float16).cuda().eval()
        patch, res = 16, 224
    else:
        from transformers import Dinov2Model
        net = Dinov2Model.from_pretrained(HF[a.model], torch_dtype=torch.float16).cuda().eval()
        patch, res = 14, 224
    G = res // patch
    P = G * G
    nl = net.config.num_hidden_layers
    layers = sorted({nl // 4, nl // 2, 3 * nl // 4, nl})  # hidden_states index (0 = embeddings)
    D = net.config.hidden_size
    dst = root / "feats" / a.model
    dst.mkdir(parents=True, exist_ok=True)
    clock = time.time()
    for n, d in enumerate(scenes):
        f_out = dst / f"{d.name}.npz"
        if f_out.exists():
            continue
        meta = json.loads((d / vdir["P"] / "meta.json").read_text())
        p, nf = meta["params"], meta["n_frames"]
        Tt = nf // 2
        t0 = p["tail"] // 2
        first_hidden = p["tail"] - 1  # 0-based index of the first frame with both balls hidden
        T = sorted({1} | set(range(t0, Tt, 3)) | {Tt - 1})
        if a.model == "videomae":
            T = [t for t in T if t == 1 or 2 * t + 1 - 4 >= first_hidden]
        tail_T = [t for t in T if t >= t0]
        t_mid = min(tail_T, key=lambda t: abs(t - (t0 + Tt) // 2))
        mA = wall_tokens(p["cA"], p["occ_width"], res, G, patch=patch)
        mB = wall_tokens(p["cB"], p["occ_width"], res, G, patch=patch)
        near = F.max_pool2d((mA | mB).float()[None, None], 3, stride=1, padding=1)[0, 0] > 0
        reg = {"A": mA.flatten(), "B": mB.flatten(), "far": (~near).flatten(), "all": torch.ones(P, dtype=torch.bool)}
        reg = {k: v.cuda() for k, v in reg.items()}
        x = {v: load_video(d / vdir[v], res).cuda() for v in VARS}  # (3, nf, res, res), ImageNet-normalised
        pooled = np.zeros((2, len(T), len(layers), len(REGIONS), D), np.float16)
        dmap = np.zeros((len(T), P), np.float32)
        grid = np.zeros((2, P, D), np.float16)
        with torch.no_grad():
            for j, t in enumerate(T):
                e = 2 * t + 1
                last = {}
                for vi, v in enumerate(VARS):
                    if a.model == "videomae":
                        idx = torch.clamp(torch.arange(e - 60, e + 1, 4), min=0)
                        inp = x[v][:, idx].permute(1, 0, 2, 3)[None].half()  # (1, 16, 3, H, W)
                        hs = net(pixel_values=inp, output_hidden_states=True).hidden_states
                        get = lambda h: h[0, -P:]  # last temporal slice
                    else:
                        inp = x[v][:, e][None].half()
                        hs = net(pixel_values=inp, output_hidden_states=True).hidden_states
                        get = lambda h: h[0, 1:1 + P]  # patch tokens (drop CLS)
                    for li, l in enumerate(layers):
                        h = F.layer_norm(get(hs[l]).float(), (D,))
                        for ri, r in enumerate(REGIONS):
                            pooled[vi, j, li, ri] = h[reg[r]].mean(0).cpu().numpy()
                    last[v] = F.layer_norm(get(hs[layers[-1]]).float(), (D,))
                    if t == t_mid:
                        grid[vi] = last[v].cpu().numpy()
                dmap[j] = (last["P"] - last["Q"]).abs().mean(-1).cpu().numpy()
        np.savez_compressed(f_out, T=np.array(T), t0=t0, t_mid=t_mid, layers=np.array(layers), pooled=pooled, dmap=dmap,
                            grid=grid, pair=np.array(p["pair"]), mA=mA.numpy(), mB=mB.numpy())
        del x
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} ({(time.time() - clock) / (n + 1):.1f}s/scene)", flush=True)
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
