"""Transfer test: does the colour-place code track the ball, or remember where each colour entered?

Train the "colour behind wall A" probe on the pairing set (pair_v1: entry side = resting wall) and apply it, frozen,
to the cross set (cross_v1: X = each ball rests behind the near wall, Y = each crosses to the far wall; in both,
c1 entered on the left). For each cross scene:
  2AFC      s(X) > s(Y), s = logit(c1) - logit(c2): the code moves toward "c2 behind A" in Y (tracking)
  Y answer  which of c1/c2 the probe puts behind A in Y: c2 = tracked, c1 = entry side (the wall it first went behind; in Y it was last seen entering the far wall)
An entry-side code gives 2AFC ~50% and Y answers ~all c1; a tracking code gives 2AFC > 50% and Y answers c2.

    python scripts/probe/pair_transfer.py vjepa2_vit_large vjepa2_1_vit_large_384 videomae
"""
import argparse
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
    return [dict(np.load(f)) | dict(name=f.stem) for f in sorted((root / "feats" / tag).glob("*.npz"))]


def tail_feat(s, li, ri, which):
    """Mean over tail tubelets (which='mean') or the first / last tail tubelet."""
    j = [k for k, t in enumerate(s["T"]) if t >= s["t0"]]
    j = {"first": j[:1], "last": j[-1:], "mean": j}[which]
    return s["pooled"][:, j, li, ri].astype(np.float32).mean(1)  # (2, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--train", default="out/pair_v1")
    ap.add_argument("--test", default="out/cross_v1")
    a = ap.parse_args()
    for tag in a.tags:
        Tr, Te = load(pathlib.Path(a.train), tag), load(pathlib.Path(a.test), tag)
        if not Tr or not Te:
            print(f"{tag}: missing features")
            continue
        layers = Tr[0]["layers"]
        print(f"\n=== {tag}: train {len(Tr)} pairing scenes, test {len(Te)} cross scenes (tail mean) ===")
        print("  block region   2AFC (X vs Y)   Y answer = tracked colour")
        for li, l in enumerate(layers):
            for ri in (3, 0):
                X = np.concatenate([tail_feat(s, li, ri, "mean") for s in Tr])
                y = np.concatenate([[PALETTE.index(s["pair"][0]), PALETTE.index(s["pair"][1])] for s in Tr])
                clf = make_pipeline(StandardScaler(), PCA(32), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
                clf.fit(X, y)
                cls = list(clf.classes_)
                afc, track = [], []
                for s in Te:
                    c1, c2 = (PALETTE.index(c) for c in s["pair"])
                    L = clf.decision_function(tail_feat(s, li, ri, "mean"))
                    sc = L[:, cls.index(c1)] - L[:, cls.index(c2)]
                    afc.append(0.5 if abs(sc[0] - sc[1]) < 1e-6 else float(sc[0] > sc[1]))
                    track.append(float(sc[1] < 0))  # in Y, c2 is behind A
                afc, track = np.array(afc), np.array(track)
                se = lambda v: 1.96 * np.sqrt(v.mean() * (1 - v.mean()) / len(v))
                print(f"  {l:5d} {REGIONS[ri]:>4}   {100 * afc.mean():5.1f}% ±{100 * se(afc):3.0f}     "
                      f"{100 * track.mean():5.1f}% ±{100 * se(track):3.0f}")


if __name__ == "__main__":
    main()
