"""Analyse the P3 colour-pairing features (pair_extract.py). CPU only.

E1 (D1)  Is the colour-place pairing decodable after both balls are hidden (past-only)? A 4-way linear probe for
         "colour behind wall A" (PCA -> logistic), cross-validated by scene. Scored as a within-scene 2AFC: for a
         scene with pair (c1, c2), correct if s(P) > s(Q), s = logit(c1) - logit(c2). P and Q hold the same colours
         and pixel-identical tails, so chance is exactly 50%. Per depth, per region (wall A / wall B / far / all),
         per tubelet (t_vis = balls visible: positive control; then the tail).
E3       Held-out combinations: the same probe trained on 5 colour pairs, tested on the 6th (leave-one-pair-out).
E4       Where it sits: region comparison (colour behind A read from wall A vs wall B tokens, and colour behind B),
         and the mean per-token |f_P - f_Q| map relative to the clip-wide level.
E2 (D2)  Predictor: (a) the same 2AFC on pooled predictor outputs (targets = the 4 tubelets after a context that
         ends with both balls hidden); (b) patching: flip = <y_patched - y_P, y_Q - y_P> / |y_Q - y_P|^2 per region
         (0: no effect, 1: the prediction moved all the way to the other pairing), for each patched token set.

    python scripts/probe/pair_analyze.py out/pair_v1 vjepa2_vit_large vjepa2_vit_large_random ...
"""
import argparse
import json
import pathlib
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
PALETTE = ("red", "yellow", "green", "blue")
REGIONS = ("A", "B", "far", "all")


def load(root, tag):
    S = []
    for f in sorted((root / "feats" / tag).glob("*.npz")):
        z = np.load(f)
        S.append({k: z[k] for k in z.files} | dict(name=f.stem))
    return S


def probe_2afc(X, scenes, ylab, pairs, train_mask=None, groups=None, n_pc=32, C=0.5, folds=10):
    """X: (n_scenes, 2, D) features of P, Q; ylab: (n_scenes, 2) colour index behind the read wall; pairs: (n, 2)
    colour indices (c1, c2) with P = c1 at A. Returns per-scene 2AFC correctness (cross-validated)."""
    n = len(X)
    if groups is None:
        groups = np.arange(n) % folds
    correct = np.full(n, np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te if train_mask is None else (~te & train_mask)
        if tr.sum() < 8:
            continue
        clf = make_pipeline(StandardScaler(), PCA(min(n_pc, 2 * tr.sum() - 1)), StandardScaler(),
                            LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[tr].reshape(-1, X.shape[-1]), ylab[tr].reshape(-1))
        cls = list(clf.classes_)
        L = clf.decision_function(X[te].reshape(-1, X.shape[-1])).reshape(te.sum(), 2, -1)
        for k, i in enumerate(np.flatnonzero(te)):
            c1, c2 = pairs[i]
            if c1 not in cls or c2 not in cls:
                continue
            s = L[k, :, cls.index(c1)] - L[k, :, cls.index(c2)]
            correct[i] = 0.5 if abs(s[0] - s[1]) < 1e-6 else float(s[0] > s[1])  # exact tie (identical inputs) = chance
    return correct


def fmt(c):
    c = c[~np.isnan(c)]
    if len(c) == 0:
        return "   n/a      "
    if np.all(c == 0.5):
        return "  50.0% (tie)    "
    m = c.mean()
    lo, hi = m - 1.96 * np.sqrt(m * (1 - m) / len(c) + 1e-9), m + 1.96 * np.sqrt(m * (1 - m) / len(c) + 1e-9)
    return f"{100 * m:5.1f}% [{100 * max(lo, 0):3.0f},{100 * min(hi, 1):3.0f}]"


def analyse(root, tag, out):
    S = load(root, tag)
    if not S:
        print(f"{tag}: no features")
        return
    n = len(S)
    pairs = np.array([[PALETTE.index(c) for c in s["pair"]] for s in S])
    yA = np.stack([pairs[:, 0], pairs[:, 1]], 1)  # colour behind A in P, Q
    yB = np.stack([pairs[:, 1], pairs[:, 0]], 1)
    pair_id = np.array([pairs[i, 0] * 4 + pairs[i, 1] for i in range(n)])
    layers = S[0]["layers"]
    res = dict(tag=tag, n=n, layers=layers.tolist())
    print(f"\n=== {tag}: {n} scenes; 2AFC accuracy, chance 50% [95% CI] ===")
    # tubelet positions relative to the tail: index 0 = t_vis; then tail tubelets at offsets 0, 3, 6, ... from t0
    offs = sorted({int(t - s["t0"]) for s in S for t in s["T"][1:]})
    offs = [o for o in offs if sum(o in (s["T"][1:] - s["t0"]) for s in S) >= 0.8 * n]

    def feat(s, off, li, ri):
        T = s["T"]
        j = 0 if off == "vis" else int(np.flatnonzero(T == s["t0"] + off)[0]) if (s["t0"] + off) in T else None
        return None if j is None else s["pooled"][:, j, li, ri].astype(np.float32)

    def run(off, li, ri, y=yA, groups=None, train_mask=None):
        X = [feat(s, off, li, ri) for s in S]
        keep = np.array([x is not None for x in X])
        Xk = np.stack([x for x in X if x is not None])
        c = np.full(n, np.nan)
        c[keep] = probe_2afc(Xk, None, y[keep], pairs[keep] if y is yA else pairs[keep][:, ::-1],
                             groups=None if groups is None else groups[keep],
                             train_mask=None if train_mask is None else train_mask[keep])
        return c

    # E1: depth x time, region 'all' and 'A'
    res["E1"] = {}
    print("E1 colour behind A, by depth (rows) and time (cols: vis = balls visible; +k = k tubelets into the tail)")
    cols = ["vis"] + offs
    for ri in (3, 0):
        print(f"  region {REGIONS[ri]}")
        print("    block " + " ".join(f"{str(o):>18}" for o in cols))
        for li, l in enumerate(layers):
            row = [run(o, li, ri) for o in cols]
            res["E1"][f"{REGIONS[ri]}_L{l}"] = {str(o): float(np.nanmean(c)) for o, c in zip(cols, row)}
            print(f"    {l:5d} " + " ".join(f"{fmt(c):>18}" for c in row))
    # pooled over the whole tail: average the probe input over tail tubelets
    li_f = len(layers) - 1
    # E3: leave-one-pair-out at the final block, first tail tubelet and +6
    print("E3 held-out colour pairs (train on 5 pairs, test on the 6th) vs within-pair CV, final block")
    res["E3"] = {}
    for o in [o for o in (0, 6) if o in offs]:
        for ri in (3, 0):
            cv = run(o, li_f, ri)
            lopo = run(o, li_f, ri, groups=pair_id)
            res["E3"][f"{REGIONS[ri]}_+{o}"] = dict(cv=float(np.nanmean(cv)), lopo=float(np.nanmean(lopo)))
            print(f"  +{o:<2} region {REGIONS[ri]:>3}: CV {fmt(cv)}  held-out pair {fmt(lopo)}")
    # E4: region comparison
    print("E4 which tokens carry it (final block): colour behind A / behind B, read from each region")
    res["E4"] = {}
    for o in [o for o in (0, 6) if o in offs]:
        for wall, y in (("A", yA), ("B", yB)):
            row = {REGIONS[ri]: run(o, li_f, ri, y=y) for ri in range(4)}
            res["E4"][f"behind{wall}_+{o}"] = {k: float(np.nanmean(v)) for k, v in row.items()}
            print(f"  +{o:<2} behind {wall}: " + "  ".join(f"{k}: {fmt(v)}" for k, v in row.items()))
    # per-token |P - Q| map, relative to the clip-wide median, averaged over the tail
    rA, rB, rF = [], [], []
    for s in S:
        j = [k for k, t in enumerate(s["T"]) if t >= s["t0"]]
        m = s["dmap"][j].mean(0)
        mA, mB = s["mA"].flatten(), s["mB"].flatten()
        base = np.median(m[~(mA | mB)])
        rA.append(m[mA].mean() / base)
        rB.append(m[mB].mean() / base)
    res["E4"]["dmap_ratio"] = dict(A=float(np.mean(rA)), B=float(np.mean(rB)))
    print(f"  |f_P - f_Q| over the tail, ratio to clip-wide median: wall A {np.mean(rA):.3f} ± {np.std(rA) / np.sqrt(n):.3f}"
          f"  wall B {np.mean(rB):.3f} ± {np.std(rB) / np.sqrt(n):.3f}")
    # E2
    if "pred_P" in S[0]:
        print("E2 predictor (context ends with both balls hidden >= 4 tubelets; targets the next 4 tubelets)")
        res["E2"] = {"read": {}, "flip": {}}
        for ri in range(4):
            X = np.stack([np.stack([s["pred_P"][ri], s["pred_Q"][ri]]).astype(np.float32) for s in S])
            c = probe_2afc(X, None, yA, pairs)
            res["E2"]["read"][REGIONS[ri]] = float(np.nanmean(c))
            print(f"  read-out, colour behind A from predicted {REGIONS[ri]:>3} tokens: {fmt(c)}")
        names = [str(x) for x in S[0]["set_names"]]
        print("  patching: flip toward the other pairing (mean ± s.e. over scenes and both directions); n tokens")
        for k in names:
            row = {}
            for ri in range(4):
                fl = []
                for s in S:
                    for tgt, src in (("P", "Q"), ("Q", "P")):
                        y0, y1 = s[f"pred_{tgt}"][ri].astype(float), s[f"pred_{src}"][ri].astype(float)
                        yp = s[f"pred_{tgt}_from_{src}_{k}"][ri].astype(float)
                        dd = y1 - y0
                        fl.append(((yp - y0) * dd).sum() / (dd * dd).sum())
                row[REGIONS[ri]] = (float(np.mean(fl)), float(np.std(fl) / np.sqrt(len(fl))))
            nt = int(np.mean([s["n_set"][names.index(k)] for s in S]))
            res["E2"]["flip"][k] = row
            print(f"    {k:>10} ({nt:5d}): " + "  ".join(f"{r} {m:+.2f}±{e:.2f}" for r, (m, e) in row.items()))
    out[tag] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("tags", nargs="+")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    out = {}
    for t in a.tags:
        analyse(root, t, out)
    dst = root / "pair_analysis.json"
    old = json.loads(dst.read_text()) if dst.exists() else {}
    old.update(out)
    dst.write_text(json.dumps(old, indent=1, default=float))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
