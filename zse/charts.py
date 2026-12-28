import os

os.environ["MPLBACKEND"] = "Agg"  # a notebook hands down a drawing mode that another environment may not have
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
HUES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.facecolor": "white", "savefig.dpi": 170})


def bare(ax, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def tradeoff(curves, point, path, title, xlabel="Printed values accepted without a person (%)"):
    """curves: name -> (accepted share, wrong per 1,000 accepted)."""
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    top = max(np.max(y[(x > 0.1) & (x < 0.93)], initial=1.0) for x, y in curves.values())
    for (name, (x, y)), c in zip(curves.items(), HUES):
        keep = x > 0.03
        ax.plot(x[keep] * 100, y[keep], color=c, lw=2.4 if c == HUES[0] else 1.8, zorder=3 if c == HUES[0] else 2, label=name)
    if point:
        ax.plot(point[0] * 100, point[1], "o", ms=9, color=HUES[0], mec="white", mew=2, zorder=5, ls="none", clip_on=False,
                label=f"Chosen cut-off: {point[0]:.0%} accepted, {point[1]:.1f} wrong per 1,000")
    bare(ax)
    ax.set(xlim=(0, 100), ylim=(0, top * 1.45), xlabel=xlabel, ylabel="Wrong per 1,000 accepted", title=title)
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncols=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def dose(lines, path, title, xlabel, ylabel, ticks=None, percent=True):
    """lines: name -> (x, y, low, high)."""
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ends, k = [], 100 if percent else 1
    for (name, (x, y, lo, hi)), c in zip(lines.items(), HUES):
        x, y, lo, hi = (np.asarray(v, float) for v in (x, y, lo, hi))
        ax.fill_between(x, lo * k, hi * k, color=c, alpha=0.1, lw=0)
        ax.plot(x, y * k, "-o", color=c, lw=2, ms=8, mec="white", mew=1.6)
        ends.append((x[-1], y[-1] * k, name, c))
    bare(ax)
    if percent:
        ax.set_ylim(0, 104)
    if ticks:
        ax.set_xticks(ticks[0], ticks[1])
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    span = np.ptp(ax.get_xlim())
    y0, y1 = ax.get_ylim()
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + (y1 - y0) * 0.07)
    if len(ends) > 1:
        for (x, y, name, c), yy in zip(ends, ys):
            ax.annotate(name, (x, y), (x + span * 0.03, yy), va="center", fontsize=9, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=c, lw=1.2, shrinkA=4, shrinkB=0))
    fig.subplots_adjust(left=0.1, right=0.78 if len(ends) > 1 else 0.96, top=0.9, bottom=0.14)
    fig.savefig(path)
    plt.close(fig)


def bars(names, values, path, title, xlabel, fmt="{:.0f}", low=None, high=None):
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(names) + 1.3))
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, height=0.62, color=HUES[0])
    if low is not None:
        ax.hlines(y, low, high, color=INK, lw=1.2)
    end = max(max(values), max(high) if high is not None else 0, 1e-9)
    for yy, v, h in zip(y, values, high if high is not None else values):
        ax.text(max(h, v, 0) + end * 0.015, yy, fmt.format(v), va="center", fontsize=9)
    ax.set_yticks(y, names)
    bare(ax, "x")
    ax.set(xlabel=xlabel, title=title, xlim=(min(0, min(values), min(low) if low is not None else 0) * 1.1, end * 1.14))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
