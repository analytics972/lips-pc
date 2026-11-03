"""Shared plotting code for the noise/mask-defect robustness figures (Fig. 9/10
in paper/paper.tex). Used by both robustness_noise_experiment.py (fresh run)
and split_robustness_figure.py (regenerate from an existing results.json,
no retraining) so the two never drift apart."""
import os
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

MODES = ["learned", "dct2d", "hadamard2d", "random"]
M_VALUES = [8, 32, 128]
GAUSSIAN_SNR_DB = [20, 10, 5, 0]
SHOT_NOISE_LEVELS = [0.05, 0.1, 0.2, 0.4]
MASK_DEFECT_ALPHAS = [0.05, 0.1, 0.2, 0.4]
COLORS = {"learned": "#d62728", "dct2d": "#1f77b4", "hadamard2d": "#2ca02c", "random": "#7f7f7f"}

# Panels where learned/dct2d/hadamard2d sit almost on top of each other (the
# finding itself -- all three are robust, only random collapses); an inset
# zoom on just those three curves separates them visually without adding new
# line styles/markers anywhere else in the paper.
INSET_MODES = ["learned", "dct2d", "hadamard2d"]
INSET_M = {32, 128}


def plot_readout(results, out_dir):
    fig, axes = plt.subplots(2, len(M_VALUES), figsize=(5 * len(M_VALUES), 8))
    for col, M in enumerate(M_VALUES):
        ax = axes[0, col]
        for mode in MODES:
            curve = results[M][mode]["gaussian_readout"]
            xs = [25] + list(GAUSSIAN_SNR_DB)
            ys = [curve["clean"]] + [curve[str(snr)] for snr in GAUSSIAN_SNR_DB]
            ax.plot(xs, ys, marker="o", label=mode, color=COLORS[mode])
        ax.set_xlabel("Readout SNR (dB)")
        ax.set_ylabel("Test accuracy" if col == 0 else "")
        ax.set_title(f"M={M}: Gaussian readout noise")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)

        ax = axes[1, col]
        for mode in MODES:
            curve = results[M][mode]["shot_readout"]
            xs = [0.0] + list(SHOT_NOISE_LEVELS)
            ys = [curve["clean"]] + [curve[str(level)] for level in SHOT_NOISE_LEVELS]
            ax.plot(xs, ys, marker="o", label=mode, color=COLORS[mode])
        ax.set_xlabel("Shot-noise level")
        ax.set_ylabel("Test accuracy" if col == 0 else "")
        ax.set_title(f"M={M}: Shot (signal-dependent) noise")
        ax.grid(alpha=0.3)

    axes[0, 0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Robustness to readout noise (MNIST)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(out_dir, "noise_robustness_readout.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def plot_defect(results, out_dir):
    fig, axes = plt.subplots(1, len(M_VALUES), figsize=(5 * len(M_VALUES), 4))
    for col, M in enumerate(M_VALUES):
        ax = axes[col]
        curves_xy = {}
        for mode in MODES:
            curve = results[M][mode]["mask_defect"]
            xs = [0.0] + list(MASK_DEFECT_ALPHAS)
            ys = [curve["clean"][0]] + [curve[str(a)][0] for a in MASK_DEFECT_ALPHAS]
            errs = [curve["clean"][1]] + [curve[str(a)][1] for a in MASK_DEFECT_ALPHAS]
            ax.errorbar(xs, ys, yerr=errs, marker="o", label=mode, color=COLORS[mode], capsize=3)
            curves_xy[mode] = (xs, ys)
        ax.set_xlabel("Mask defect strength (alpha, fraction of matrix std)")
        ax.set_ylabel("Test accuracy" if col == 0 else "")
        ax.set_title(f"M={M}: Mask fabrication defects")
        ax.grid(alpha=0.3)

        if M in INSET_M:
            all_y = [y for mode in INSET_MODES for y in curves_xy[mode][1]]
            pad = 0.1 * (max(all_y) - min(all_y) + 1e-6)
            ylo, yhi = min(all_y) - pad, max(all_y) + pad
            axins = inset_axes(ax, width="55%", height="45%", loc="center right",
                                borderpad=1.5)
            for mode in INSET_MODES:
                xs, ys = curves_xy[mode]
                axins.plot(xs, ys, marker="o", markersize=3, color=COLORS[mode])
            axins.set_xlim(ax.get_xlim())
            axins.set_ylim(ylo, yhi)
            axins.tick_params(labelsize=7)
            axins.grid(alpha=0.3)
            mark_inset(ax, axins, loc1=2, loc2=3, fc="none", ec="0.5", lw=0.7)

    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Robustness to mask fabrication defects (MNIST)")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    path = os.path.join(out_dir, "noise_robustness_defect.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def plot_all(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plot_readout(results, out_dir)
    plot_defect(results, out_dir)
