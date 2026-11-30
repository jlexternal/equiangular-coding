"""Reproduce the figures and numbers in the post.

    python make_figures.py      # writes figures/*.png and prints the results table
"""
import numpy as np
import torch
import matplotlib.pyplot as plt

from equiangular_loss import equiangular_separation_loss

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]   # validated categorical slots 1-3

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "legend.frameon": False, "savefig.dpi": 200,
})


def fig_angle_vs_k():
    k = np.arange(1, 65)
    fig, ax = plt.subplots(figsize=(7, 4))
    for rho, col in zip([1.0, 0.5, 0.25], SERIES):
        ang = np.degrees(np.arccos(np.sqrt(rho / k)))
        ax.plot(k, ang, color=col, lw=2, label=f"ρ = {rho}")
        ax.annotate(f"ρ = {rho}", (1, max(ang[0], 3)), xytext=(-6, 0),
                    textcoords="offset points", ha="right", va="center",
                    color=TEXT, fontsize=10)
    ax.axhline(90, color=TEXT2, lw=1, ls="--")
    ax.text(2, 88.3, "orthogonal (90°)", color=TEXT2, fontsize=9, va="top")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64])
    ax.set_xlim(0.5, 100); ax.set_ylim(0, 92)
    ax.set_xlabel("number of B axes, k")
    ax.set_ylabel("equiangular angle, degrees")
    ax.set_title("Largest achievable angle to every B axis: arccos(√(ρ/k))", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(0.88, 0.02))
    fig.tight_layout(); fig.savefig("figures/angle_vs_k.png"); plt.close(fig)


def run_toy(rho_target, n=16, d=6, k=4, T=2000, steps=3000, seed=0):
    torch.manual_seed(seed)
    z = torch.randn(T, d)                       # shared generative process
    W_A = torch.nn.Parameter(torch.randn(d, n) * 0.3)
    W_B = torch.nn.Parameter(torch.randn(d, n) * 0.3)
    opt = torch.optim.Adam([W_A, W_B], lr=1e-2)
    log = []
    for step in range(steps):
        h_A = z @ W_A + 0.05 * torch.randn(T, n)
        h_B = z @ W_B + 0.05 * torch.randn(T, n)
        loss, s = equiangular_separation_loss(h_A, h_B, k, rho_target=rho_target)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 10 == 0 or step == steps - 1:
            log.append((step, s["angles_deg"], s["rho"]))
    return log, s


def fig_training(results, k=4):
    fig, axes = plt.subplots(1, len(results), figsize=(9, 3.8), sharey=True)
    for ax, (rho_t, (log, s)) in zip(axes, results.items()):
        steps = np.array([l[0] for l in log])
        ang = np.array([l[1] for l in log])
        for j in range(ang.shape[1]):
            ax.plot(steps, ang[:, j], color=SERIES[0], lw=1.5, alpha=0.85)
        tgt = s["target_angle_deg"]
        ax.axhline(tgt, color=TEXT, lw=1, ls="--")
        ax.text(steps[-1], tgt + 2, f"target {tgt:.1f}°", ha="right", va="bottom",
                color=TEXT, fontsize=9)
        ax.set_title(f"target overlap ρ = {rho_t}", loc="left")
        ax.set_xlabel("training step")
        ax.set_xscale("symlog", linthresh=100)
        ax.set_xlim(0, steps[-1]); ax.set_ylim(0, 92)
        ax.set_xticks([0, 10, 100, 1000]); ax.set_xticklabels(["0", "10", "100", "1000"])
    axes[0].set_ylabel(f"angle from A's axis to each\nof B's {k} axes, degrees")
    fig.suptitle("A's axis converges to the same angle from every B axis",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout(); fig.savefig("figures/training.png"); plt.close(fig)


if __name__ == "__main__":
    fig_angle_vs_k()
    results = {rho: run_toy(rho) for rho in (1.0, 0.5)}
    fig_training(results)
    print("| target ρ | final ρ | A variance on top axis | angles to B's 4 axes | predicted |")
    print("|---|---|---|---|---|")
    for rho, (_, s) in results.items():
        angs = ", ".join(f"{a:.1f}°" for a in s["angles_deg"])
        print(f"| {rho} | {s['rho']:.3f} | {100 * s['conc']:.1f}% | {angs} | "
              f"{s['target_angle_deg']:.1f}° |")
