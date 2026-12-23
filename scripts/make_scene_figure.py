"""Figure: sample frames from one last-seen scene and one tracking scene (needs rendered scenes in out/).

    python scripts/make_scene_figure.py [--pair 0000_D16] [--cross 0000_D10]   # -> paper/fig_scenes.pdf
"""
import argparse
import json
import pathlib

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
INK, INK2, HL = "#191919", "#666666", "#257de0"
plt.rcParams.update({"font.family": "serif", "font.size": 8})


def runs(frames):
    """Split sorted frame indices into contiguous runs."""
    out, cur = [], [frames[0]]
    for f in frames[1:]:
        if f == cur[-1] + 1:
            cur.append(f)
        else:
            out.append(cur)
            cur = [f]
    return out + [cur]


def load(d, v, f):
    x = np.asarray(Image.open(d / v / f"rgba_{f:05d}.png").convert("RGB"))
    h = x.shape[0]
    return x[int(0.30 * h):int(0.78 * h)]  # the band with the walls and the balls' lane


def strip(fig, gs_row, d, vs, frames, labels, title, tail):
    n = len(frames)
    for r, v in enumerate(vs):
        for c, f in enumerate(frames):
            ax = fig.add_subplot(gs_row[r, c])
            ax.imshow(load(d, v, f))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(HL if f >= tail else INK2)
                s.set_linewidth(1.6 if f >= tail else 0.5)
            if r == 0:
                ax.set_title(f"frame {f + 1}\n{labels[c]}", fontsize=7, color=INK)
            if c == 0:
                ax.set_ylabel(v, rotation=0, labelpad=12, fontsize=9, color=INK, va="center")
    return title


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="0000_D16")
    ap.add_argument("--cross", default="0000_D10")
    a = ap.parse_args()
    dp = REPO / "out/pair_v1/scenes" / a.pair
    dc = REPO / "out/cross_v1/scenes" / a.cross

    mp = json.loads((dp / "P/meta.json").read_text())
    tp, n = mp["params"]["tail"], mp["n_frames"]
    last_vis = max(max(i for i, x in enumerate(b["visible_px"]) if x > 0) for b in mp["balls"])
    fp = [1, (1 + last_vis) // 2, last_vis, tp, (tp + n - 1) // 2, n - 1]
    lp = ["entering", "rolling in", "going behind", "both hidden", "hidden", "end of clip"]

    my = json.loads((dc / "Y/meta.json").read_text())
    tc = my["params"]["tail"]
    pick = []
    for b in my["balls"]:  # each ball in Y: entry run, then the run in the gap between the walls
        rs = runs([i for i, x in enumerate(b["visible_px"]) if x > 0])
        pick += [rs[0][len(rs[0]) // 2], rs[-1][len(rs[-1]) // 2]]
    pick.sort()
    fc = pick + [tc, n - 1]
    e = my["params"]["entry"]
    lc = [f"{e['L']} enters", f"Y: {e['L']} crosses", f"{e['R']} enters", f"Y: {e['R']} crosses", "both hidden",
          "end of clip"]

    fig = plt.figure(figsize=(7.0, 3.8))
    outer = fig.add_gridspec(2, 1, hspace=0.5, top=0.86, bottom=0.02, left=0.05, right=0.99)
    g1 = outer[0].subgridspec(2, 6, wspace=0.05, hspace=0.06)
    g2 = outer[1].subgridspec(2, 6, wspace=0.05, hspace=0.06)
    strip(fig, g1, dp, ("P", "Q"), fp, lp, "", tp)
    strip(fig, g2, dc, ("X", "Y"), fc, lc, "", tc)
    b = mp["params"]["colours"]
    fig.text(0.05, 0.975, f"A  Last-seen set: P puts {b['P']['L']} behind the left wall, Q swaps the colours",
             fontsize=8.5, color=INK)
    fig.text(0.05, 0.47, f"B  Tracking set: same entry sides; in Y each ball crosses to the far wall while hidden",
             fontsize=8.5, color=INK)
    out = REPO / "paper" / "fig_scenes.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print("->", out, "frames", fp, fc)


if __name__ == "__main__":
    main()
