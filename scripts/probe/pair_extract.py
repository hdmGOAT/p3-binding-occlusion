"""Extract features for the P3 colour-pairing set (pair_scene.py): E1/E3/E4 (encoder, past-only) and E2 (predictor).

Per scene, variants P (c1 behind A, c2 behind B) and Q (colours swapped). From params.tail on, P and Q are
pixel-identical, so any P/Q difference in a past-only feature at a tail tubelet is memory of the history, and since
both variants hold the same colours and both walls hide a ball, it can only be a colour-place binding.

Encoder, past-only (tubelets <= t given, read at t), at tubelets T = [t_vis] + tail tubelets (every 3rd, + last):
  pooled LN features over wall A / wall B / far tokens / all tokens, at 4 depths (blocks 1/4, 1/2, 3/4, final)
  per-token |LN f_P - LN f_Q| (final block) for maps; full final-block token grid at one mid-tail tubelet.
Predictor (E2; skipped with --no_pred or --random): context = tubelets < tc (tc = t0 + 4; both balls hidden for the
last 4+ context tubelets), targets = the next 4 tubelets. Pooled outputs (A / B / far / all, mean over target
tubelets) for P, Q, and for P with context tokens patched in from Q (and Q from P):
  hist        every token of the tubelets before the tail (when the balls were visible / going in)
  hid         every token of the hidden context tubelets (t0 .. tc-1): the encoder's memory
  hid_walls   wall A + B tokens of the hidden context tubelets
  hid_wallA   wall A tokens of the hidden context tubelets
  hid_rand    random tokens of the hidden context tubelets, as many as hid_walls
  hist_walls  wall A + B tokens of the tubelets before the tail

    python scripts/probe/pair_extract.py out/pair_v1 --model vjepa2_vit_large --res 256
    python scripts/probe/pair_extract.py out/pair_v1 --model vjepa2_1_vit_large_384 --res 384
    python scripts/probe/pair_extract.py out/pair_v1 --model vjepa2_vit_large --res 256 --random
    python scripts/probe/pair_extract.py out/cross_v1 --model vjepa2_vit_large --res 256 --vars X,Y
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

from common import VJEPA2_ROOT as REPO  # noqa: E402
sys.path.insert(0, str(REPO))
VARS = ("P", "Q")
REGIONS = ("A", "B", "far", "all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--random", action="store_true", help="randomly initialised encoder (control)")
    ap.add_argument("--no_pred", action="store_true")
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--vars", default="P,Q", help="variant dirs read as (P, Q): first = c1 behind A (cross set: X,Y)")
    a = ap.parse_args()
    vdir = dict(zip(VARS, a.vars.split(",")))
    root = pathlib.Path(a.root)
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    from src.hub import backbones
    torch.manual_seed(0)
    enc, pred = getattr(backbones, a.model)(pretrained=not a.random)
    enc = enc.cuda().eval()
    do_pred = not (a.no_pred or a.random)
    if do_pred:
        pred = pred.cuda().eval()
    D, G = enc.embed_dim, a.res // 16
    P = G * G
    nb = len(enc.blocks)
    layers = sorted({nb // 4 - 1, nb // 2 - 1, 3 * nb // 4 - 1, nb - 1})
    cap = {}
    hooks = [enc.blocks[i].register_forward_hook(lambda m, i_, o, k=i: cap.__setitem__(k, o[0] if isinstance(o, tuple) else o)) for i in layers]
    tag = a.model + ("_random" if a.random else "")
    dst = root / "feats" / tag
    dst.mkdir(parents=True, exist_ok=True)
    t0_clock = time.time()
    for n, d in enumerate(scenes):
        f_out = dst / f"{d.name}.npz"
        if f_out.exists():
            continue
        meta = json.loads((d / vdir["P"] / "meta.json").read_text())
        p, nf = meta["params"], meta["n_frames"]
        Tt = nf // 2
        t0 = p["tail"] // 2  # first tubelet with both frames at or after the tail frame
        T = sorted({1} | set(range(t0, Tt, 3)) | {Tt - 1})
        t_mid = min(T[1:], key=lambda t: abs(t - (t0 + Tt) // 2))
        mA = wall_tokens(p["cA"], p["occ_width"], a.res, G)
        mB = wall_tokens(p["cB"], p["occ_width"], a.res, G)
        near = F.max_pool2d((mA | mB).float()[None, None], 3, stride=1, padding=1)[0, 0] > 0
        reg = {"A": mA.flatten(), "B": mB.flatten(), "far": (~near).flatten(), "all": torch.ones(P, dtype=torch.bool)}
        reg = {k: v.cuda() for k, v in reg.items()}
        x = {v: load_video(d / vdir[v], a.res)[None].cuda() for v in VARS}
        pooled = np.zeros((2, len(T), len(layers), len(REGIONS), D), np.float16)
        dmap = np.zeros((len(T), P), np.float32)
        grid = np.zeros((2, P, D), np.float16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for j, t in enumerate(T):
                ctx = torch.arange((t + 1) * P, device="cuda")[None]
                last = {}
                for vi, v in enumerate(VARS):
                    enc(x[v], masks=[ctx])
                    for li, l in enumerate(layers):
                        h = F.layer_norm(cap[l].float()[0, t * P:], (D,))
                        for ri, r in enumerate(REGIONS):
                            pooled[vi, j, li, ri] = h[reg[r]].mean(0).cpu().numpy()
                    last[v] = F.layer_norm(cap[layers[-1]].float()[0, t * P:], (D,))
                    if t == t_mid:
                        grid[vi] = last[v].cpu().numpy()
                dmap[j] = (last["P"] - last["Q"]).abs().mean(-1).cpu().numpy()
        rec = dict(T=np.array(T), t0=t0, t_mid=t_mid, layers=np.array(layers), pooled=pooled, dmap=dmap, grid=grid,
                   pair=np.array(p["pair"]), mA=mA.numpy(), mB=mB.numpy())
        if do_pred:
            tc = min(t0 + 4, Tt - a.horizon)
            ctx = torch.arange(tc * P, device="cuda")[None]
            tg = torch.arange(tc * P, (tc + a.horizon) * P, device="cuda")[None]
            tok = torch.arange(tc * P, device="cuda")
            tub, sp = tok // P, tok % P
            walls = (reg["A"] | reg["B"])[sp]
            hid = tub >= t0
            g = torch.Generator(device="cpu").manual_seed(n)
            hidx = torch.nonzero(hid).flatten()
            n_w = int((walls & hid).sum())
            rand = torch.zeros_like(hid)
            rand[hidx[torch.randperm(len(hidx), generator=g)[:n_w].cuda()]] = True
            sets = dict(hist=~hid, hid=hid, hid_walls=walls & hid, hid_wallA=reg["A"][sp] & hid, hid_rand=rand,
                        hist_walls=walls & ~hid)

            def pool_pred(h):
                o = pred(h, [ctx], [tg])
                o = (o[0] if isinstance(o, tuple) else o)[0].float()
                o = F.layer_norm(o, (o.shape[-1],)).view(a.horizon, P, -1)
                return np.stack([o[:, reg[r]].mean((0, 1)).cpu().numpy() for r in REGIONS]).astype(np.float16)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                h = {v: enc(x[v], masks=[ctx]) for v in VARS}
                out = {f"pred_{v}": pool_pred(h[v]) for v in VARS}
                for k, m in sets.items():
                    for src, tgt in (("Q", "P"), ("P", "Q")):
                        hp = h[tgt].clone()
                        hp[0, m] = h[src][0, m]
                        out[f"pred_{tgt}_from_{src}_{k}"] = pool_pred(hp)
            rec.update(out, tc=tc, n_set=np.array([int(sets[k].sum()) for k in sets]), set_names=np.array(list(sets)))
        np.savez_compressed(f_out, **rec)
        del x
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} pair={p['pair']} t0={t0} "
              f"({(time.time() - t0_clock) / (n + 1):.0f}s/scene)", flush=True)
    for hk in hooks:
        hk.remove()
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
