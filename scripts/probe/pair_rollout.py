"""C5 / D3 for P3: does the colour-place pairing survive a multi-step latent rollout of the V-JEPA 2 predictor?

Context = encoder output (past-only by construction) for tubelets < tc, tc = t0 + 1 (the context ends one tubelet
after both balls are hidden). Then steps of H = 4 tubelets to the end of the clip (about 4-5 steps):
  ar      autoregressive: step k is predicted from the real context plus the predictions of steps < k, fed back as
          context tokens (predictions are LN-space; they are mapped to the encoder-output statistics of the same
          clip, per feature, before being fed back)
  direct  step k is predicted in one call from the real context alone (no compounding; isolates horizon from drift)
Per step: pooled predicted features (A / B / far / all, mean over the step's tubelets), P and Q.
Analysis (pair_analyze.probe_2afc): within-scene 2AFC per step and mode, CV by scene; and a fixed probe trained on
step 1 and applied to later steps (is the code itself stable?).

Only V-JEPA 2: V-JEPA 2.1's predictor outputs teacher features (1664-d) that cannot be fed back into its 1024-d
context without a learned map.

    python scripts/probe/pair_rollout.py out/pair_v1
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
from pair_analyze import PALETTE, probe_2afc, fmt  # noqa: E402

from common import VJEPA2_ROOT as REPO  # noqa: E402
sys.path.insert(0, str(REPO))
VARS = ("P", "Q")
REGIONS = ("A", "B", "far", "all")


def extract(a, root, dst):
    from src.hub import backbones
    enc, pred = backbones.vjepa2_vit_large(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D, G = enc.embed_dim, 256 // 16
    P = G * G
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    dst.mkdir(parents=True, exist_ok=True)
    clock = time.time()
    for n, d in enumerate(scenes):
        f_out = dst / f"{d.name}.npz"
        if f_out.exists():
            continue
        meta = json.loads((d / "P" / "meta.json").read_text())
        p = meta["params"]
        Tt = meta["n_frames"] // 2
        t0 = p["tail"] // 2
        tc = t0 + 1
        K = (Tt - tc) // a.horizon
        mA = wall_tokens(p["cA"], p["occ_width"], 256, G)
        mB = wall_tokens(p["cB"], p["occ_width"], 256, G)
        near = F.max_pool2d((mA | mB).float()[None, None], 3, stride=1, padding=1)[0, 0] > 0
        reg = [r.cuda() for r in (mA.flatten(), mB.flatten(), (~near).flatten(), torch.ones(P, dtype=torch.bool))]
        out = {m: np.zeros((2, K, 4, D), np.float16) for m in ("ar", "direct")}
        ctx = torch.arange(tc * P, device="cuda")
        for vi, v in enumerate(VARS):
            x = load_video(d / v, 256)[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                h = enc(x, masks=[ctx[None]]).float()  # (1, tc*P, D)
                mu, sd = h[0].mean(0), h[0].std(0)
                hist_x, hist_i = h, ctx
                for k in range(K):
                    tg = torch.arange((tc + k * a.horizon) * P, (tc + (k + 1) * a.horizon) * P, device="cuda")
                    for mode in ("ar", "direct"):
                        cx, ci = (hist_x, hist_i) if mode == "ar" else (h, ctx)
                        o = pred(cx.half(), [ci[None]], [tg[None]])
                        o = (o[0] if isinstance(o, tuple) else o)[0].float()  # (H*P, D), LN space
                        ol = F.layer_norm(o, (D,)).view(a.horizon, P, D)
                        out[mode][vi, k] = np.stack([ol[:, r].mean((0, 1)).cpu().numpy() for r in reg])
                        if mode == "ar":
                            fb = F.layer_norm(o, (D,)) * sd + mu  # back to encoder-output statistics
                            hist_x = torch.cat([hist_x, fb[None]], 1)
                            hist_i = torch.cat([hist_i, tg])
            del x
            torch.cuda.empty_cache()
        np.savez_compressed(f_out, ar=out["ar"], direct=out["direct"], tc=tc, t0=t0, pair=np.array(p["pair"]))
        print(f"scene {n + 1}/{len(scenes)} {d.name} K={K} ({(time.time() - clock) / (n + 1):.0f}s/scene)", flush=True)


def analyse(dst):
    S = [dict(np.load(f)) for f in sorted(dst.glob("*.npz"))]
    pairs = np.array([[PALETTE.index(c) for c in s["pair"]] for s in S])
    yA = np.stack([pairs[:, 0], pairs[:, 1]], 1)
    K = min(s["ar"].shape[1] for s in S)
    res = {}
    print(f"\nV-JEPA 2 rollout, {len(S)} scenes, {K} steps of 4 tubelets from tc = t0 + 1; 2AFC (chance 50%)")
    for ri in (3, 0):
        print(f"  region {REGIONS[ri]}")
        for mode in ("direct", "ar"):
            row = []
            for k in range(K):
                X = np.stack([s[mode][:, k, ri].astype(np.float32) for s in S])
                row.append(probe_2afc(X, None, yA, pairs))
            res[f"{mode}_{REGIONS[ri]}"] = [float(np.nanmean(c)) for c in row]
            print(f"    {mode:>6}: " + "  ".join(f"step {k + 1} {fmt(c)}" for k, c in enumerate(row)))
        # fixed probe: train on step 1 (ar = direct at step 1), test on later ar steps, CV by scene
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        n = len(S)
        g = np.arange(n) % 10
        acc = np.full((K, n), np.nan)
        X1 = np.stack([s["ar"][:, 0, ri].astype(np.float32) for s in S])
        for f in range(10):
            tr, te = g != f, g == f
            clf = make_pipeline(StandardScaler(), PCA(32), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
            clf.fit(X1[tr].reshape(-1, X1.shape[-1]), yA[tr].reshape(-1))
            cls = list(clf.classes_)
            for k in range(K):
                for i in np.flatnonzero(te):
                    L = clf.decision_function(S[i]["ar"][:, k, ri].astype(np.float32))
                    c1, c2 = pairs[i]
                    sc = L[:, cls.index(c1)] - L[:, cls.index(c2)]
                    acc[k, i] = float(sc[0] > sc[1])
        res[f"fixed_{REGIONS[ri]}"] = [float(np.nanmean(acc[k])) for k in range(K)]
        print(f"     fixed probe (step-1 trained, ar): " + "  ".join(f"step {k + 1} {fmt(acc[k])}" for k in range(K)))
    (dst.parent.parent / "rollout_vjepa2.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--analyse_only", action="store_true")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    dst = root / "feats" / "vjepa2_vit_large_rollout"
    if not a.analyse_only:
        extract(a, root, dst)
    analyse(dst)


if __name__ == "__main__":
    main()
