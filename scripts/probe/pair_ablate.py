"""Ablation of the V-JEPA predictor's context (Q2: do predictions depend on the binding?), static set.

Same context / target split as pair_extract.py (context = tubelets < tc, tc = t0 + 4, i.e. both balls hidden for the
last 4+ context tubelets; targets = the next 4 tubelets). For a token set S of the context we remove the binding
information carried by S and read the binding from the forecast with a probe trained on intact forecasts:

  pair-mean ablation   h_P[S] = h_Q[S] = (h_P[S] + h_Q[S]) / 2   removes exactly what differs between the matched
                       clips in S (the binding) and leaves everything they share untouched
  frame-mean ablation  each token in S <- the mean of all tokens of its tubelet in the same clip (removes all
                       token-specific content in S, a harsher control)

Token sets (hidden phase = context tubelets with both balls occluded):
  hid_walls      tokens of both walls, hidden phase
  hid_wallA      tokens of wall A, hidden phase
  hid_nonwall    all other hidden-phase tokens
  hid            all hidden-phase tokens
  hist           all tokens before the hidden phase (balls visible / going behind)
  keep_hid_walls every context token EXCEPT the hidden-phase wall tokens (sufficiency: is the walls' memory enough?)
  rand<k>        k = 0..9: random hidden-phase tokens, as many as hid_walls (10 independent draws per scene)

    python scripts/probe/pair_ablate.py out/pair_v1 --model vjepa2_vit_large --res 256
    python scripts/probe/pair_ablate.py out/pair_v1 --model vjepa2_1_vit_large_384 --res 384
    python scripts/probe/pair_ablate.py out/pair_v1 --analyze vjepa2_vit_large vjepa2_1_vit_large_384
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from common import load_video, wall_tokens  # noqa: E402
from common import VJEPA2_ROOT as REPO  # noqa: E402

sys.path.insert(0, str(REPO))
REGIONS = ("A", "B", "far", "all")
N_RAND = 10
SETS = ("hid_walls", "hid_wallA", "hid_nonwall", "hid", "hist", "keep_hid_walls")


def extract(root, model, res, horizon=4):
    import torch
    import torch.nn.functional as F
    from src.hub import backbones
    torch.manual_seed(0)
    enc, pred = getattr(backbones, model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    G = res // 16
    P = G * G
    dst = root / "ablate" / model
    dst.mkdir(parents=True, exist_ok=True)
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    clock = time.time()
    for n, d in enumerate(scenes):
        f_out = dst / f"{d.name}.npz"
        if f_out.exists():
            continue
        p = json.loads((d / "P" / "meta.json").read_text())["params"]
        nf = json.loads((d / "P" / "meta.json").read_text())["n_frames"]
        Tt, t0 = nf // 2, p["tail"] // 2
        tc = min(t0 + 4, Tt - horizon)
        mA = wall_tokens(p["cA"], p["occ_width"], res, G)
        mB = wall_tokens(p["cB"], p["occ_width"], res, G)
        near = F.max_pool2d((mA | mB).float()[None, None], 3, stride=1, padding=1)[0, 0] > 0
        reg = {"A": mA.flatten(), "B": mB.flatten(), "far": (~near).flatten(), "all": torch.ones(P, dtype=torch.bool)}
        reg = {k: v.cuda() for k, v in reg.items()}
        ctx = torch.arange(tc * P, device="cuda")[None]
        tg = torch.arange(tc * P, (tc + horizon) * P, device="cuda")[None]
        tok = torch.arange(tc * P, device="cuda")
        tub, sp = tok // P, tok % P
        walls = (reg["A"] | reg["B"])[sp]
        hid = tub >= t0
        sets = dict(hid_walls=walls & hid, hid_wallA=reg["A"][sp] & hid, hid_nonwall=hid & ~walls, hid=hid, hist=~hid,
                    keep_hid_walls=~(walls & hid))
        g = torch.Generator(device="cpu").manual_seed(1000 + n)
        hidx = torch.nonzero(hid).flatten().cpu()
        n_w = int(sets["hid_walls"].sum())
        for k in range(N_RAND):
            m = torch.zeros_like(hid)
            m[hidx[torch.randperm(len(hidx), generator=g)[:n_w]].cuda()] = True
            sets[f"rand{k}"] = m

        def pool_pred(h):
            o = pred(h, [ctx], [tg])
            o = (o[0] if isinstance(o, tuple) else o)[0].float()
            o = F.layer_norm(o, (o.shape[-1],)).view(horizon, P, -1)
            return np.stack([o[:, reg[r]].mean((0, 1)).cpu().numpy() for r in REGIONS]).astype(np.float16)

        x = {v: load_video(d / v, res)[None].cuda() for v in ("P", "Q")}
        out = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            h = {v: enc(x[v], masks=[ctx]) for v in ("P", "Q")}
            D = h["P"].shape[-1]
            fmean = {v: h[v][0].view(tc, P, D).mean(1, keepdim=True).expand(tc, P, D).reshape(tc * P, D) for v in h}
            for v in ("P", "Q"):
                out[f"{v}__intact"] = pool_pred(h[v])
            for name, m in sets.items():
                avg = (h["P"][0, m] + h["Q"][0, m]) / 2
                for v in ("P", "Q"):
                    hp = h[v].clone()
                    hp[0, m] = avg
                    out[f"{v}__pm_{name}"] = pool_pred(hp)
                    if name == "hid_walls" or name.startswith("rand"):
                        hf = h[v].clone()
                        hf[0, m] = fmean[v][m]
                        out[f"{v}__fm_{name}"] = pool_pred(hf)
        np.savez_compressed(f_out, pair=np.array(p["pair"]), tc=tc, t0=t0, n_walls=n_w, **out)
        del x, h
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} walls={n_w} tokens ({(time.time() - clock) / (n + 1):.1f}s/scene)",
              flush=True)
    print("->", dst)


def analyze(root, models, folds=10):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    PALETTE = ("red", "yellow", "green", "blue")
    res = {}
    for model in models:
        files = sorted((root / "ablate" / model).glob("*.npz"))
        Z = [np.load(f) for f in files]
        conds = [k.split("__", 1)[1] for k in Z[0].files if k.startswith("P__")]
        n = len(Z)
        pairs = np.array([[PALETTE.index(c) for c in z["pair"]] for z in Z])  # P: c1 behind A
        y = np.stack([pairs[:, 0], pairs[:, 1]], 1)  # colour behind A in P, Q
        groups = np.arange(n) % folds
        res[model] = {}
        print(f"=== {model}: {n} scenes; forecast read with a probe trained on intact forecasts (held-out scenes) ===")
        for ri, r in enumerate(REGIONS):
            X = {c: np.stack([np.stack([z[f"P__{c}"][ri], z[f"Q__{c}"][ri]]) for z in Z]).astype(np.float32)
                 for c in conds}
            M = {c: np.full(n, np.nan) for c in conds}  # per-scene margin s_P - s_Q (> 0 = correct)
            for gi in range(folds):
                te, tr = groups == gi, groups != gi
                clf = make_pipeline(StandardScaler(), PCA(32), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
                clf.fit(X["intact"][tr].reshape(-1, X["intact"].shape[-1]), y[tr].reshape(-1))
                cls = list(clf.classes_)
                for c in conds:
                    L = clf.decision_function(X[c][te].reshape(-1, X[c].shape[-1])).reshape(te.sum(), 2, -1)
                    for k, i in enumerate(np.flatnonzero(te)):
                        c1, c2 = pairs[i]
                        s = L[k, :, cls.index(c1)] - L[k, :, cls.index(c2)]
                        M[c][i] = s[0] - s[1]
            base = np.nanmean(M["intact"])
            row = {}
            for c in conds:
                acc = float(np.nanmean(np.where(np.abs(M[c]) < 1e-6, 0.5, M[c] > 0)))
                row[c] = dict(acc=acc, kept=float(np.nanmean(M[c]) / base))
            for abl in ("pm", "fm"):
                rk = np.array([row[f"{abl}_rand{k}"]["kept"] for k in range(N_RAND)])
                ra = np.array([row[f"{abl}_rand{k}"]["acc"] for k in range(N_RAND)])
                row[f"{abl}_rand"] = dict(acc=float(ra.mean()), kept=float(rk.mean()), kept_min=float(rk.min()),
                                          kept_max=float(rk.max()),
                                          frac_rand_below_walls=float((rk <= row[f"{abl}_hid_walls"]["kept"]).mean()))
            res[model][r] = row
            if r in ("A", "all"):
                print(f"  forecast read at {r:>3}: intact {100 * row['intact']['acc']:.1f}%")
                for c in [f"pm_{s}" for s in SETS] + ["pm_rand", "fm_hid_walls", "fm_rand"]:
                    q = row[c]
                    extra = (f"  (10 draws: kept {100 * q['kept_min']:.0f}-{100 * q['kept_max']:.0f}%;"
                             f" draws at or below walls: {q['frac_rand_below_walls']:.0%})") if c.endswith("rand") else ""
                    print(f"    {c:<18} acc {100 * q['acc']:5.1f}%   binding margin kept {100 * q['kept']:6.1f}%{extra}")
    (root / "ablate_vjepa.json").write_text(json.dumps(res, indent=1))
    print("->", root / "ablate_vjepa.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--analyze", nargs="*")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    if a.analyze is not None:
        analyze(root, a.analyze or ["vjepa2_vit_large"])
    else:
        extract(root, a.model, a.res)


if __name__ == "__main__":
    main()
