"""Robustness of the P3 binding results: pre-specified read-out, nonlinear probe, permutation nulls, replication.

Pre-specified cell per model (fixed before looking; no best-layer picking):
  video encoders  final block, region 'all' (and wall A), mean over tail tubelets
  CUT3R           recurrent state mean, mean over the tail frames read
  SmolVLM2        final layer, answer position (L18 reported separately as a replication of a post-hoc pick)
Probes: linear (as before) and an MLP (one hidden layer of 64, L2 1.0), both on StandardScaler -> PCA32.
Null: per-scene random swap of the two clips' features (labels fixed), rerun the whole CV; reports the null mean,
which absorbs any small-n CV bias, and a one-sided permutation p. Transfer pair -> cross: exact binomial p.
--subset new: cross scenes with id >= 36 only (replication set for the 36-scene results).

    python scripts/probe/pair_robust.py [--subset all|old|new] [--perms 100]
"""
import argparse
import json
import pathlib
import sys
import warnings

import numpy as np
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pair_analyze import PALETTE  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOTS = {"pair": pathlib.Path("out/pair_v1"), "cross": pathlib.Path("out/cross_v1")}
ENC = {"V-JEPA 2": "vjepa2_vit_large", "V-JEPA 2.1": "vjepa2_1_vit_large_384", "VideoMAE": "videomae",
       "DINOv2": "dinov2", "random": "vjepa2_vit_large_random"}


def make(kind, n_tr):
    head = (LogisticRegression(C=0.5, max_iter=2000) if kind == "linear" else
            MLPClassifier((64,), alpha=1.0, max_iter=1500, random_state=0))
    return make_pipeline(StandardScaler(), PCA(min(32, 2 * n_tr - 1), random_state=0), StandardScaler(), head)


def score(clf, X2, c1, c2):
    cls = list(clf.classes_)
    if c1 not in cls or c2 not in cls:
        return np.nan
    if hasattr(clf, "decision_function"):
        L = clf.decision_function(X2)
    else:
        L = np.log(clf.predict_proba(X2) + 1e-9)
    s = L[:, cls.index(c1)] - L[:, cls.index(c2)]
    return 0.5 if abs(s[0] - s[1]) < 1e-6 else float(s[0] > s[1])


def cv(X, pairs, kind, folds=10):
    n = len(X)
    y = np.stack([pairs[:, 0], pairs[:, 1]], 1)
    g = np.arange(n) % folds
    out = np.full(n, np.nan)
    for f in range(folds):
        te, tr = g == f, g != f
        clf = make(kind, tr.sum()).fit(X[tr].reshape(-1, X.shape[-1]), y[tr].reshape(-1))
        for i in np.flatnonzero(te):
            out[i] = score(clf, X[i], *pairs[i])
    return out


def null(X, pairs, kind, perms, rng):
    from joblib import Parallel, delayed
    flips = [rng.random(len(X)) < 0.5 for _ in range(perms)]  # same draws as the serial version

    def one(f):
        Xp = X.copy()
        Xp[f] = X[f][:, ::-1]
        return np.nanmean(cv(Xp, pairs, kind))
    return np.array(Parallel(n_jobs=N_JOBS)(delayed(one)(f) for f in flips))


import os
N_JOBS = int(os.environ.get("ROBUST_JOBS", "14"))


def transfer(Xtr, ptr, Xte, pte, kind):
    clf = make(kind, len(Xtr)).fit(Xtr.reshape(-1, Xtr.shape[-1]), np.stack([ptr[:, 0], ptr[:, 1]], 1).reshape(-1))
    return np.array([score(clf, Xte[i], *pte[i]) for i in range(len(Xte))])


def enc_feats(root, tag, ri, names=None):
    X, P, N = [], [], []
    for f in sorted((root / "feats" / tag).glob("*.npz")):
        if names is not None and f.stem not in names:
            continue
        z = np.load(f)
        j = [k for k, t in enumerate(z["T"]) if t >= z["t0"]]
        X.append(z["pooled"][:, j, -1, ri].astype(np.float32).mean(1))
        P.append([PALETTE.index(c) for c in z["pair"]])
        N.append(f.stem)
    return np.stack(X), np.array(P), N


def dict_feats(root, fname, pick):
    d = np.load(root / "feats" / fname, allow_pickle=True)["data"].item()
    names = sorted(d)
    return (np.stack([pick(d[s]) for s in names]).astype(np.float32),
            np.array([[PALETTE.index(c) for c in d[s]["pair"]] for s in names]), names)


def keep(N, subset):
    ids = np.array([int(s.split("_")[0]) for s in N])
    return {"all": np.ones(len(N), bool), "old": ids < 36, "new": ids >= 36}[subset]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="all")
    ap.add_argument("--perms", type=int, default=100)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    models = {}
    for name, tag in ENC.items():
        for ri, rn in ((3, "all"), (0, "A")):
            models[f"{name} [{rn}]"] = lambda root, tag=tag, ri=ri: enc_feats(root, tag, ri)
    models["CUT3R [state]"] = lambda root: dict_feats(root, "cut3r_224.npz", lambda s: s["feats"][:, 1:, 0, 3].mean(1))
    models["SmolVLM2 [L24 answer]"] = lambda root: dict_feats(root, "smolvlm2_probe.npz", lambda s: s["feats"][:, 3, 1])
    models["SmolVLM2 [L18 answer, post-hoc]"] = lambda root: dict_feats(root, "smolvlm2_probe.npz", lambda s: s["feats"][:, 2, 1])
    res = {}
    print(f"cross subset: {a.subset}; {a.perms} permutations (MLP: {a.perms // 4}); 2AFC %, null mean, one-sided p")
    hdr = f"{'model':34} {'probe':6} {'pair CV':>18} {'cross CV':>22} {'transfer':>16}"
    print(hdr)
    for name, get in models.items():
        try:
            Xp, Pp, _ = get(ROOTS["pair"])
            Xc, Pc, Nc = get(ROOTS["cross"])
        except FileNotFoundError:
            continue
        k = keep(Nc, a.subset)
        Xc, Pc = Xc[k], Pc[k]
        if len(Xc) < 20:
            continue
        for kind in ("linear", "mlp"):
            perms = a.perms if kind == "linear" else max(a.perms // 4, 10)
            r = {}
            for sname, X, P in (("pair", Xp, Pp), ("cross", Xc, Pc)):
                obs = np.nanmean(cv(X, P, kind))
                nl = null(X, P, kind, perms, rng)
                r[sname] = dict(acc=float(obs), null=float(nl.mean()), p=float((1 + (nl >= obs).sum()) / (1 + perms)), n=len(X))
            t = transfer(Xp, Pp, Xc, Pc, kind)
            t = t[~np.isnan(t)]
            r["transfer"] = dict(acc=float(t.mean()), p=float(binomtest(int(round(t.sum())), len(t), 0.5, alternative="greater").pvalue), n=len(t))
            res[f"{name} {kind}"] = r
            f = lambda d: f"{100 * d['acc']:5.1f} (null {100 * d['null']:4.1f}, p={d['p']:.3f})"
            print(f"{name:34} {kind:6} {f(r['pair']):>18} {f(r['cross']):>22} {100 * r['transfer']['acc']:5.1f} (p={r['transfer']['p']:.3f})", flush=True)
    pathlib.Path(f"out/cross_v1/robust_{a.subset}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
