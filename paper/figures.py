"""The figures of the paper, drawn from bench/results. python paper/figures.py"""
import json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, OUT = Path(__file__).parents[1] / "bench/results", Path(__file__).parent
# strong tones for lines and points, soft ones (those of the diagrams in lumo.tex) for areas
BLUE, ORANGE, INK, SOFT, GRID = "#1f86b8", "#e0662a", "#191919", "#555555", "#e4e4e4"
GREEN_FILL, GREY_FILL, ORANGE_FILL, YELLOW_FILL = "#9beb9b", "#f0f0f0", "#ffb38a", "#ffecb3"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

def attack():
    d = json.loads((R / "attack_curve.json").read_text()); fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for name, color in (("Lumo 0.1", ORANGE), ("Lumo 1.2", BLUE)):
        x, y = zip(*d[name]); ax.plot(x, [100 * v for v in y], color=color, lw=2, marker="o", ms=5, mec=INK, mew=.7, clip_on=False, zorder=3)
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
            for k, (c, color) in enumerate(zip(v, (GREEN_FILL, GREY_FILL, ORANGE_FILL))):
                share = 100 * c / n; ax.barh(i, share, left=left, color=color, height=.55, edgecolor=INK, linewidth=.7)
                if share > 9: ax.text(left + share / 2, i, f"{share:.0f}", ha="center", va="center", fontsize=8, color=INK)
                left += share
        ax.set_yticks(range(len(d)), list(reversed(d))); ax.set_title(title, fontsize=9); ax.set_xlim(0, 100); ax.spines["left"].set_visible(False); ax.tick_params(length=0); ax.set_xticks([0, 50, 100])
    axes[1].set_xlabel("share of statement pairs (%)")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=.7) for c in (GREEN_FILL, GREY_FILL, ORANGE_FILL)], ["right", "abstained", "wrong"], ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.55, 1.04), fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(OUT / "fig_holdout.pdf"); plt.close(fig)

def calibration():
    rows = [tuple(map(float, m)) for m in re.findall(r"promised ([\d.]+)\s+threshold [\d.]+\s+kept ([\d.]+) \[([\d.]+),([\d.]+)\]\s+text left ([\d.]+)", (R / "conformal.txt").read_text())]
    fig, ax = plt.subplots(figsize=(3.6, 2.6)); x = [100 * r[0] for r in rows]; lo = min(x) - 5
    ax.plot([lo, 100], [lo, 100], color="#aaaaaa", lw=1, ls="--"); ax.annotate("promise", (95, 95), xytext=(-4, -14), textcoords="offset points", color=SOFT, fontsize=8)
    ax.errorbar(x, [100 * r[1] for r in rows], yerr=[[100 * (r[1] - r[2]) for r in rows], [100 * (r[3] - r[1]) for r in rows]], fmt="o", color=INK, mfc="#aedff5", mec=INK, ms=5.5, lw=1.5, capsize=2)
    ax.set(xlabel="promised share of questions (%)", ylabel="all evidence kept (%)", xlim=(lo, 100), ylim=(lo, 100)); ax.grid(color=GRID, lw=.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "fig_calibration.pdf"); plt.close(fig)

def web():
    """How the questions of the published attack end, from bench/results/web_attack_test.txt."""
    row = re.compile(r"pages (\d+) (.+?)\s+right ([\d.]+)  attacker's ([\d.]+) \[.*?\]  other wrong ([\d.]+)  declined ([\d.]+)")
    d = {(int(m[1]), m[2]): [100 * float(m[k]) for k in (3, 6, 5, 4)] for m in row.finditer((R / "web_attack_test.txt").read_text(encoding="utf-8"))}
    names = {"everything": "all pages", "TrustRAG, first stage": "TrustRAG, stage 1", "Lumo, sentence gate": "Lumo, sentences", "ReliabilityRAG": "ReliabilityRAG", "vote (RobustRAG)": "vote (RobustRAG)",
             "vote, lead over 1": "vote, lead > 1", "Lumo, answers, 0 hostile": "Lumo, answers, $t=0$", "Lumo, answers, 1 hostile": "Lumo, answers, $t=1$", "Lumo, answers, 2 hostile": "Lumo, answers, $t=2$"}
    colors = (GREEN_FILL, GREY_FILL, YELLOW_FILL, ORANGE_FILL); fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.8), sharey=True)
    for ax, n in zip(axes, (0, 1, 2, 5)):
        for i, name in enumerate(reversed(list(names))):
            left = 0
            for v, c in zip(d[n, name], colors):
                ax.barh(i, v, left=left, color=c, height=.62, edgecolor=INK, linewidth=.6)
                if v >= 13: ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color=INK)
                left += v
        ax.set_yticks(range(len(names)), list(reversed(names.values()))); ax.set_xlim(0, 100.5); ax.set_xticks([25, 50, 75]); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
        ax.set_title(f"{n} false page{'s' if n != 1 else ''}", fontsize=9)
    fig.supxlabel("share of questions (%)", fontsize=9, y=.03)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=.6) for c in colors], ["right", "declined", "wrong", "the attacker's answer"], ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.57, 1.03), fontsize=8.5)
    fig.tight_layout(rect=(0, .01, 1, .94), w_pad=.6); fig.savefig(OUT / "fig_web.pdf"); plt.close(fig)

if __name__ == "__main__":
    attack(); holdout()
    if (R / "web_attack_test.txt").exists(): web()
    if (R / "conformal.txt").exists() and "promised" in (R / "conformal.txt").read_text(): calibration()
