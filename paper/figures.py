"""The figures of the paper, drawn from bench/results. python paper/figures.py"""
import json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, OUT = Path(__file__).parents[1] / "bench/results", Path(__file__).parent
BLUE, ORANGE, AQUA, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

def attack():
    d = json.loads((R / "attack_curve.json").read_text()); fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for name, color in (("Lumo 0.1", ORANGE), ("Lumo 1.1", BLUE)):
        x, y = zip(*d[name]); ax.plot(x, [100 * v for v in y], color=color, lw=2, marker="o", ms=5, mec="white", mew=1, clip_on=False, zorder=3)
        ax.annotate(name, (x[-1], 100 * y[-1]), xytext=(0, 7), textcoords="offset points", ha="right", color=INK)
    ax.set(xlabel="web sites that publish the contradicting version", ylabel="curated statements lost (%)", ylim=(0, 40), xlim=(0, 20.5), xticks=[1, 2, 3, 5, 10, 20])
    ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(OUT / "fig_attack.pdf"); plt.close(fig)

def holdout():
    # first score on each set: right, abstained, wrong (bench/results, commit messages of the freezes)
    rows = {"Hold-out 3": {"Lumo 0.1": (31, 20, 9), "NLI model": (41, 1, 18), "Lumo 1.0": (57, 3, 0), "Lumo 1.1": None},
            "Hold-out 4": {"Lumo 0.1": (31, 18, 11), "NLI model": (38, 2, 20), "Lumo 1.0": (33, 21, 6), "Lumo 1.1": (53, 4, 3)},
            "Hold-out 5 (final rules)": {"Lumo 0.1": (26, 25, 9), "NLI model": (42, 1, 17), "Lumo 1.0": (37, 19, 4), "Lumo 1.1": (51, 9, 0)}}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2), sharey=True)
    for ax, (title, d) in zip(axes, rows.items()):
        for i, (name, v) in enumerate(reversed(d.items())):
            if v is None:
                ax.text(2, i, "used in development", va="center", fontsize=8, color=SOFT); continue
            left, n = 0, sum(v)
            for k, (c, color) in enumerate(zip(v, (BLUE, "#d9d9d9", ORANGE))):
                share = 100 * c / n; ax.barh(i, share, left=left, color=color, height=.55, edgecolor="white", linewidth=1.5)
                if share > 9: ax.text(left + share / 2, i, f"{share:.0f}", ha="center", va="center", fontsize=8, color="white" if k == 0 else INK)
                left += share
        ax.set_yticks(range(len(d)), list(reversed(d))); ax.set_title(title, fontsize=9); ax.set_xlim(0, 100); ax.spines["left"].set_visible(False); ax.tick_params(length=0); ax.set_xticks([0, 50, 100])
    axes[1].set_xlabel("share of statement pairs (%)")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, "#d9d9d9", ORANGE)], ["right", "abstained", "wrong"], ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.55, 1.04), fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(OUT / "fig_holdout.pdf"); plt.close(fig)

def calibration():
    rows = [tuple(map(float, m)) for m in re.findall(r"promised ([\d.]+)\s+threshold [\d.]+\s+kept ([\d.]+) \[([\d.]+),([\d.]+)\]\s+text left ([\d.]+)", (R / "conformal.txt").read_text())]
    fig, ax = plt.subplots(figsize=(3.6, 2.6)); x = [100 * r[0] for r in rows]; lo = min(x) - 5
    ax.plot([lo, 100], [lo, 100], color="#aaaaaa", lw=1, ls="--"); ax.annotate("promise", (95, 95), xytext=(-4, -14), textcoords="offset points", color=SOFT, fontsize=8)
    ax.errorbar(x, [100 * r[1] for r in rows], yerr=[[100 * (r[1] - r[2]) for r in rows], [100 * (r[3] - r[1]) for r in rows]], fmt="o", color=BLUE, ms=5, lw=1.5, capsize=2)
    ax.set(xlabel="promised share of questions (%)", ylabel="all evidence kept (%)", xlim=(lo, 100), ylim=(lo, 100)); ax.grid(color=GRID, lw=.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "fig_calibration.pdf"); plt.close(fig)

if __name__ == "__main__":
    attack(); holdout()
    if (R / "conformal.txt").exists() and "promised" in (R / "conformal.txt").read_text(): calibration()
