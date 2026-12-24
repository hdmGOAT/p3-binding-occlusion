"""Results figure of the P3 note from the result files in results/ (no GPU, no features needed).

    python scripts/make_figure.py            # -> paper/fig_results.pdf
"""
import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
RES = REPO / "results"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})


def ci(p, n):
    return 1.96 * np.sqrt(max(p * (1 - p), 1e-9) / n) * 100


def chance(ax):
    ax.axhline(50, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=0)


def panel_a(ax):
    d = json.loads((RES / "pair_v1/pair_analysis.json").read_text())
    c3 = json.loads((RES / "pair_v1/cut3r_224.json").read_text())
    series = [("V-JEPA 2", "vjepa2_vit_large", "all_L23", BLUE, "o", "-"),
              ("V-JEPA 2.1", "vjepa2_1_vit_large_384", "all_L23", ORANGE, "s", "-"),
              ("VideoMAE", "videomae", "all_L24", AQUA, "^", "-"),
              ("Random weights", "vjepa2_vit_large_random", "all_L23", GREY, "v", "--"),
              ("DINOv2 (frame)", "dinov2", "all_L24", GREY, "D", ":")]
    for name, tag, key, col, mk, ls in series:
        e = d[tag]["E1"][key]
        ts = [t for t in e if t != "vis"]
        x = [-4] + [2 * int(t) for t in ts]
        y = [100 * e["vis"]] + [100 * e[t] for t in ts]
        ax.plot(x, y, color=col, marker=mk, ms=3.5, lw=1.4, ls=ls, label=name)
    s = c3["pair_cv_state_all"]
    ax.plot([-4, 0, 6, 12, 18], [100 * v for v in s[:5]], color=YELLOW, marker="P", ms=4, lw=1.4,
            label="CUT3R (recurrent state)")
    chance(ax)
    ax.axvspan(-6, -2, color="#efefef", zorder=-1)
    ax.text(-4.6, 64, "balls visible", ha="center", va="center", rotation=90, fontsize=6.5, color=INK2)
    ax.set_xticks([-4, 0, 12, 24, 36], ["", "0", "12", "24", "36"])
    ax.set_xlim(-6, 38)
    ax.set_ylim(15, 106)
    ax.set_xlabel("frames after both balls are hidden")
    ax.set_ylabel("within-scene 2AFC accuracy (%)")
    ax.set_title("A  Static set: colour bound to occluding wall", loc="left", fontsize=8.5, color=INK)
    ax.legend(fontsize=6.5, loc="lower left", ncol=2, handlelength=2.2, borderaxespad=0.2)


def panel_b(ax):
    r = json.loads((RES / "cross_v1/robust_all.json").read_text())
    models = [("V-JEPA\n2", "V-JEPA 2 [all]"), ("V-JEPA\n2.1", "V-JEPA 2.1 [all]"), ("Video-\nMAE", "VideoMAE [all]"),
              ("Random\nweights", "random [all]"), ("CUT3R\nstate", "CUT3R [state]"), ("Smol-\nVLM2\nL24", "SmolVLM2 [L24 answer]")]
    for i, (lab, key) in enumerate(models):
        for j, (probe, fill) in enumerate((("linear", True), ("mlp", False))):
            q = r[f"{key} {probe}"]
            for k, (what, col, dx) in enumerate((("transfer", GREY, -0.17), ("cross", BLUE, 0.17))):
                p, n = q[what]["acc"], q[what]["n"]
                xx = i + dx + (j - 0.5) * 0.12
                ax.errorbar(xx, 100 * p, yerr=ci(p, n), fmt="o" if fill else "o", ms=4, color=col,
                            mfc=col if fill else "white", mew=1.0, elinewidth=0.8, capsize=0)
    chance(ax)
    ax.set_xticks(range(len(models)), [m[0] for m in models], fontsize=6.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("2AFC accuracy (%), 120 scenes")
    ax.set_title("B  Tracking set: ball crosses to the other wall", loc="left", fontsize=8.5, color=INK)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="probe trained on crossing clips"),
         plt.Line2D([], [], marker="o", ls="", color=GREY, ms=4, label="static-set probe, transferred"),
         plt.Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="linear"),
         plt.Line2D([], [], marker="o", ls="", color=INK2, mfc="white", ms=4, label="one hidden layer")]
    ax.legend(handles=h, fontsize=6.5, loc="lower left", ncol=1, frameon=False)


def panel_c(ax):
    # equal token counts: both walls' tokens vs as many random tokens, hidden context tubelets; read at wall A
    vals = {"V-JEPA 2": (0.20, 0.04), "V-JEPA 2.1": (0.24, 0.04)}  # results/pair_v1/analysis.log, E2 patching
    x = np.arange(len(vals))
    w = 0.34
    for k, (lab, col) in enumerate((("wall tokens", BLUE), ("random tokens (same count)", GREY))):
        b = ax.bar(x + (k - 0.5) * (w + 0.03), [v[k] for v in vals.values()], width=w, color=col, label=lab)
        for rect in b:
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.006, f"{rect.get_height():.2f}",
                    ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, list(vals), fontsize=7)
    ax.set_ylim(0, 0.3)
    ax.set_ylabel("forecast shift toward swapped pairing")
    ax.set_title("C  Predictor: transplanting hidden-phase tokens", loc="left", fontsize=8.5, color=INK)
    ax.legend(fontsize=6.5, loc="upper left")


def panel_d(ax):
    v = json.loads((RES / "pair_v1/vlm_probe_smolvlm2.json").read_text())
    L = [6, 12, 18, 24]
    for key, lab, col, mk in (("pair_cv_answer", "static set, probe trained on static set", BLUE, "o"),
                              ("cross_cv_answer", "tracking set, probe trained on crossing clips", ORANGE, "s"),
                              ("transfer_answer", "tracking set, static-set probe transferred", AQUA, "^")):
        ax.plot(L, [100 * a for a in v[key]], color=col, marker=mk, ms=3.5, lw=1.4, label=lab)
    ax.axhline(48.8, color=INK2, lw=1.0, ls="--")
    ax.text(24, 53, "spoken answer,\ntracking set: 49%", fontsize=6.5, color=INK2, ha="right")
    chance(ax)
    ax.set_xticks(L)
    ax.set_ylim(0, 106)
    ax.set_xlabel("SmolVLM2 layer (answer position)")
    ax.set_ylabel("2AFC accuracy (%)")
    ax.set_title("D  Video-language model: represented, not used", loc="left", fontsize=8.5, color=INK)
    ax.legend(fontsize=6.5, loc="lower right")


def main():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
    panel_a(axs[0, 0])
    panel_b(axs[0, 1])
    panel_c(axs[1, 0])
    panel_d(axs[1, 1])
    fig.tight_layout(h_pad=1.6, w_pad=1.4)
    out = REPO / "paper" / "fig_results.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print("->", out)


if __name__ == "__main__":
    main()
