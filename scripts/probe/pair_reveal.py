"""Reveal test (violation of expectation) on the V-JEPA predictor, without a probe.

Each scene of pair_reveal_v1 / cross_reveal_v1 is the scene of pair_v1 / cross_v1 (same seed, pixel-identical up to
the reveal) extended so that both walls fall `reveal_hold` frames after both balls are hidden. The two clips (a, b) =
(P, Q) or (X, Y) are pixel-identical until the walls move and differ afterwards only where the balls are.

The context ends before the walls start to move (open loop), and the predictor forecasts every remaining tubelet.
Errors e(c, t) = mean |forecast from context c - target features of clip t| are always compared on the SAME target
frames, so that anything in the targets themselves cancels:

    dS(t) = e(other clip's context, t) - e(t's own context, t)     averaged over t in {a, b}

dS > 0: the context that actually preceded the reveal predicts it better, i.e. the forecast expects the true
arrangement. In the tracking set this asks whether the model expects each ball behind the wall it crossed to.
Two context ends are used: 3 tubelets before the reveal tubelet (so the first target tubelets are still pre-reveal,
pixel-identical in both clips: a built-in baseline where dS should be ~0) and the last tubelet before the walls move.

Targets: V-JEPA 2 -> layer_norm(encoder(full clip)); V-JEPA 2.1 -> layer_norm(ViT-G teacher(full clip)), the space its
predictor is trained on. Both see the whole clip, so their targets at a frame can carry information from other
frames; we measure this as the target difference between the two clips at pixel-identical pre-reveal tubelets.

Regions: `zone` = patches where the two clips' pixels ever differ after the reveal (where the balls are revealed),
applied at every target tubelet; `all` = every patch.

    python scripts/probe/pair_reveal.py out/pair_reveal_v1 --model vjepa2_vit_large --res 256
    python scripts/probe/pair_reveal.py out/pair_reveal_v1 --model vjepa2_1_vit_large_384 --res 384
    python scripts/probe/pair_reveal.py out/pair_reveal_v1 --analyze vjepa2_vit_large vjepa2_1_vit_large_384
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from common import load_video  # noqa: E402
from common import VJEPA2_ROOT as REPO  # noqa: E402

sys.path.insert(0, str(REPO))
BEFORE = 3  # the early context ends this many tubelets before the reveal tubelet


def variants(d):
    vs = sorted(v.name for v in d.iterdir() if (v / "meta.json").exists())
    assert len(vs) == 2, vs
    return vs


MAX_FRAMES = 64  # the V-JEPA predictors have positions for 32 tubelets (64 frames) only
MIN_AFTER = 16   # frames kept from the first moving wall frame (the walls lie flat after ~15)
MIN_ENTRY = 4    # frames of each ball's visible entry that must stay inside the window


def window(d, vs, meta):
    """[s, e) frames to score, fixed by a rule that does not look at the model: the earliest 64-frame window (even
    frames) that keeps MIN_AFTER frames from the first moving frame; scenes where it would cut a ball's visible entry
    to fewer than MIN_ENTRY frames are skipped."""
    p, nf = meta["params"], meta["n_frames"]
    e = min(nf - nf % 2, MAX_FRAMES)
    need = p["reveal"] - 1 + MIN_AFTER
    if e < need:
        e = need + need % 2
    s = max(0, e - MAX_FRAMES)
    s += s % 2
    e = min(e, s + MAX_FRAMES, nf - nf % 2)
    if e < need:
        return None, None, "clip too short after the reveal"
    for v in vs:
        for b in json.loads((d / v / "meta.json").read_text())["balls"]:
            f = np.flatnonzero(np.array(b["visible_px"]) > 0)
            entry = np.split(f, np.flatnonzero(np.diff(f) > 1) + 1)[0]
            if (entry >= s).sum() < MIN_ENTRY:
                return None, None, f"window [{s}, {e}) keeps {(entry >= s).sum()} entry frames of {v}:{b['side']}"
    return s, e, ""


def extract(root, model, res):
    import torch
    import torch.nn.functional as F
    from src.hub import backbones
    torch.manual_seed(0)
    enc, pred = getattr(backbones, model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    is21 = "2_1" in model
    teacher = None
    if is21:
        from teacher import load_teacher, teacher_targets
        teacher = load_teacher()
    G = res // 16
    P = G * G
    dst = root / "reveal" / model
    dst.mkdir(parents=True, exist_ok=True)
    scenes = sorted(d.parent for d in (root / "scenes").glob("*/DONE"))
    clock = time.time()
    for n, d in enumerate(scenes):
        f_out = dst / f"{d.name}.npz"
        if f_out.exists():
            continue
        a, b = variants(d)
        meta = json.loads((d / a / "meta.json").read_text())
        p = dict(meta["params"])
        s, e, why = window(d, (a, b), meta)
        if s is None:
            print(f"scene {n + 1}/{len(scenes)} {d.name} skipped: {why}", flush=True)
            (dst / f"{d.name}.skip").write_text(why)
            continue
        p["tail"], p["reveal"] = p["tail"] - s, p["reveal"] - s  # frame numbers inside the window
        Tt, R = (e - s) // 2, p["reveal"]
        t_rev = (R - 1) // 2  # tubelet holding the first moving frame; tubelets < t_rev are all static
        x = {v: load_video(d / v, res)[None, :, s: e].cuda() for v in (a, b)}
        t_h = p["tail"] // 2  # first tubelet entirely after both balls are hidden (frame 2 t_h >= tail - 1)
        # zone: patches whose pixels differ between the clips at any frame (only after the reveal)
        dpx = (x[a][0] - x[b][0]).abs().amax(0)  # (T, H, W)
        assert float(dpx[p["tail"] - 1: R - 1].max()) < 1e-6, "clips differ while both balls are hidden"
        zone_t = dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6  # (Tt, G, G)
        zone = zone_t[t_rev:].any(0).flatten()  # where the clips differ once the walls move
        def targets(clip):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                z = teacher_targets(teacher, clip) if is21 else F.layer_norm(enc(clip).float()[0], (enc.embed_dim,))
            return z.view(clip.shape[2] // 2, P, -1)

        # full: targets from the whole clip (carry the clip's history); clean: targets from the clip only from t_h on,
        # where the two clips start pixel-identical, so neither target carries a history that favours one context
        tgt = {"full": {v: targets(x[v]) for v in (a, b)},
               "clean": {v: targets(x[v][:, :, 2 * t_h:]) for v in (a, b)}}
        # causal: target at tubelet j from frames of tubelets t_h .. j only (last tubelet of that clip), so the two
        # clips' targets are identical until the walls move and differ afterwards only through what is revealed
        j0 = t_rev - BEFORE
        tgt["causal"] = {v: torch.stack([targets(x[v][:, :, 2 * t_h: 2 * (j + 1)])[-1] for j in range(j0, Tt)])
                         for v in (a, b)}
        off = {"full": 0, "clean": t_h, "causal": j0}  # tubelet index of target row 0
        # target difference between the clips per tubelet (tubelets t_h .. t_rev - 1 are pixel-identical)
        tdiff = {k: np.array([float((tgt[k][a][j] - tgt[k][b][j]).abs().mean()) for j in range(len(tgt[k][a]))])
                 for k in tgt}
        rec = dict(window=np.array([s, e]), scene=d.name, vars=np.array([a, b]), t_rev=t_rev, Tt=Tt, t_h=t_h, tdiff_full=tdiff["full"],
                   tdiff_clean=tdiff["clean"], tdiff_causal=tdiff["causal"], zone=zone.cpu().numpy(),
                   pair=np.array(p.get("pair", list(p.get("entry", {}).values()))))
        for tag, tc in (("early", t_rev - BEFORE), ("late", t_rev)):
            ctx = torch.arange(tc * P, device="cuda")[None]
            tg = torch.arange(tc * P, Tt * P, device="cuda")[None]
            fc = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in (a, b):
                    o = pred(enc(x[v], masks=[ctx]), [ctx], [tg])
                    fc[v] = (o[0] if isinstance(o, tuple) else o)[0].float().view(Tt - tc, P, -1)
            # e[c][t]: (n_target_tubelets, P) per-token L1 error of context c's forecast against clip t's targets
            for k in tgt:
                for c in (a, b):
                    for t in (a, b):
                        e = (fc[c] - tgt[k][t][tc - off[k]:]).abs().mean(-1)
                        rec[f"{k}_{tag}_e_{c}{t}"] = e.cpu().numpy().astype(np.float32)
            rec[f"{tag}_tc"] = tc
        np.savez_compressed(f_out, **rec)
        del x, tgt
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} reveal tubelet {t_rev}/{Tt} zone {int(zone.sum())} patches "
              f"({(time.time() - clock) / (n + 1):.0f}s/scene)", flush=True)
    print("->", dst)


def wilcoxon_p(v):
    from scipy.stats import wilcoxon
    v = v[np.abs(v) > 0]
    return float(wilcoxon(v).pvalue) if len(v) > 5 else float("nan")


def analyze(root, models):
    res = {}
    for model in models:
        Z = [dict(np.load(f)) for f in sorted((root / "reveal" / model).glob("*.npz"))]
        if not Z:
            continue
        a, b = [str(v) for v in Z[0]["vars"]]
        print(f"=== {model}: {len(Z)} scenes ({a} vs {b}) ===")
        res[model] = {}
        for k in [k for k in ("full", "clean", "causal") if f"tdiff_{k}" in Z[0]]:
            if k == "causal":  # rows start BEFORE tubelets ahead of the reveal tubelet
                pre = np.array([z[f"tdiff_{k}"][:BEFORE].mean() for z in Z])
            else:
                s0 = (lambda z: int(z["t_h"])) if k == "full" else (lambda z: 0)  # row of tubelet t_h
                pre = np.array([z[f"tdiff_{k}"][s0(z): s0(z) + int(z["t_rev"]) - int(z["t_h"])].mean() for z in Z])
            post = np.array([z[f"tdiff_{k}"][-4:].mean() for z in Z])
            print(f"  [{k} targets] difference between the two clips' targets: hidden, pixel-identical tubelets "
                  f"{1e3 * pre.mean():.2f}; walls down {1e3 * post.mean():.2f} (ratio {pre.mean() / post.mean():.2f})")
            res[model][k] = dict(target_diff_pre=float(pre.mean()), target_diff_post=float(post.mean()))
            for tag in ("early", "late"):
                res[model][k][tag] = {}
                for reg in ("zone", "all"):
                    per = {}  # window -> per-scene dS
                    for z in Z:
                        tc, tr, Tt = int(z[f"{tag}_tc"]), int(z["t_rev"]), int(z["Tt"])
                        rel = np.arange(tc, Tt) - tr
                        m = z["zone"] if reg == "zone" else np.ones_like(z["zone"])
                        e = {c + t: z[f"{k}_{tag}_e_{c}{t}"][:, m].mean(1) for c in (a, b) for t in (a, b)}
                        dS = 0.5 * ((e[b + a] - e[a + a]) + (e[a + b] - e[b + b]))  # other ctx - own ctx, same target
                        base = 0.5 * (e[a + a] + e[b + b])
                        for w, sel in (("pre-reveal", rel < 0), ("walls falling", (rel >= 0) & (rel < 8)),
                                       ("walls down", rel >= 8)):
                            if sel.any():
                                per.setdefault(w, []).append((dS[sel].mean(), base[sel].mean()))
                    print(f"    context ends {'3 tubelets before' if tag == 'early' else 'just before'} the walls move,"
                          f" region {reg}:")
                    for w, v in per.items():
                        v = np.array(v)
                        d = v[:, 0]
                        q = dict(dS=float(d.mean()), se=float(d.std() / np.sqrt(len(d))), pos=float((d > 0).mean()),
                                 p=wilcoxon_p(d), rel=float(d.mean() / v[:, 1].mean()), n=len(d))
                        res[model][k][tag][f"{reg}_{w}"] = q
                        print(f"      {w:<14} dS {1e3 * q['dS']:+7.3f} ± {1e3 * q['se']:.3f} x1e-3  "
                              f"({100 * q['rel']:+.2f}% of the error)  scenes > 0: {q['pos']:4.0%}  p = {q['p']:.1e}")
    out = root / "reveal_vjepa.json"
    out.write_text(json.dumps(res, indent=1))
    print("->", out)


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
