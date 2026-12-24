"""Figures 2 and 3 of the paper, from the summaries of a run.

  figure2.pdf  every effect with the card that predicts it, with the other theory's card and with the neutral card, next
               to the baselines; and the curves behind the effects, with the personal descriptions
  figure3.pdf  (a) the same effects with a second student LLM, (b, c) misconception use and recall over long sequences

Colour follows the mechanism: forgetting is blue, revision is orange; controls and baselines are grey.
Usage: python -m experiments.figures figure2 figure3      -> runs/<run>/figures/
Figure 3 reads the second run from LEARNSIM_REPLICATION (default: glm-5.2).
"""

import os

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon

from experiments import common as C
from experiments.tables import summary

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#555555",
        "xtick.color": "#444444",
        "ytick.color": "#222222",
        "axes.labelcolor": "#222222",
    }
)
BLUE, ORANGE = "#257de0", "#f47230"
DARK = {BLUE: "#123f75", ORANGE: "#8f3407"}  # darker step of each hue (second line of a panel)
TINT = {BLUE: "#a9cbf3", ORANGE: "#fbc3a7"}  # lighter step (other theory's card)
CTRL, SLATE, INK, MUTED, GRID = "#b9bec5", "#8a94a1", "#222222", "#6b6b6b", "#ebebeb"
W = 6.3  # width of both figures in inches


ROWS = [
    ("LS", "LearnSim"),
    ("other", "other theory’s card"),
    ("neutral", "neutral card"),
    ("B-prompt", "B-prompt"),
    ("B-prompt-free", "B-prompt-free"),
    ("B-mem", "B-mem"),
    ("B-cardprompt", "B-cardprompt"),
]
FAMILIES = [
    (
        "Forgetting cards",
        BLUE,
        [
            (
                "Forgetting",
                "forgetting: recall(d0)-recall(d60)",
                {"LS": "LS", "other": "LS-F2", "neutral": "LS-F0"},
                {"LS": "F1", "other": "F2", "neutral": "F0"},
                "day 0 − day 60",
            ),
            (
                "Frequency",
                "frequency: recall(massed)-recall(once)",
                {"LS": "LS", "other": "LS-F2", "neutral": "LS-F0"},
                {"LS": "F1", "other": "F2", "neutral": "F0"},
                "3 episodes − 1",
            ),
            (
                "Spacing",
                "spacing: recall(spaced)-recall(massed)",
                {"LS": "LS-F2", "other": "LS", "neutral": "LS-F0", "B-cardprompt": "B-cardprompt-F2"},
                {"LS": "F2", "other": "F1", "neutral": "F0"},
                "spaced − massed",
            ),
        ],
    ),
    (
        "Revision cards",
        ORANGE,
        [
            (
                "Selective",
                "selective: mis(generic)-mis(targeted+bare)",
                {"LS": "LS", "other": "LS-W2", "neutral": "LS-W0"},
                {"LS": "W1", "other": "W2", "neutral": "W0"},
                "generic − 2 corrections",
            ),
            (
                "Gradual",
                "gradual: mis(targeted)-mis(targeted+bare)",
                {"LS": "LS", "other": "LS-W2", "neutral": "LS-W0"},
                {"LS": "W1", "other": "W2", "neutral": "W0"},
                "1 correction − 2",
            ),
            (
                "Refutation",
                "refutation: mis(expository)-mis(refutation)",
                {"LS": "LS-W2", "other": "LS", "neutral": "LS-W0", "B-cardprompt": "B-cardprompt-W2"},
                {"LS": "W2", "other": "W1", "neutral": "W0"},
                "expository − refutation",
            ),
        ],
    ),
]


def card(fig, x, y, text, fc, tc="white", w=0.165, h=0.108):
    """A small card with a folded corner, centred at (x, y) in inches."""
    t, c = fig.dpi_scale_trans, 0.036
    x0, x1, y0, y1 = x - w / 2, x + w / 2, y - h / 2, y + h / 2
    fig.add_artist(
        Polygon(
            [(x0, y0), (x1, y0), (x1, y1 - c), (x1 - c, y1), (x0, y1)],
            closed=True,
            fc=fc,
            ec=fc,
            lw=0.5,
            joinstyle="round",
            transform=t,
            zorder=6,
        )
    )
    fig.add_artist(
        Polygon(
            [(x1 - c, y1), (x1 - c, y1 - c), (x1, y1 - c)],
            closed=True,
            fc="white",
            ec=fc,
            lw=0.5,
            joinstyle="round",
            transform=t,
            zorder=7,
        )
    )
    fig.text(
        x - 0.008,
        y - 0.004,
        text,
        transform=t,
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=tc,
        zorder=8,
    )


def axes_in(fig, x, y, w, h):
    """Axes placed in inches from the lower left corner."""
    width, height = fig.get_size_inches()
    return fig.add_axes([x / width, y / height, w / width, h / height])


def plain(ax):
    """The look that all panels share."""
    ax.tick_params(length=2, width=0.5, pad=1.2, labelsize=6.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ Figure 2
def effects(fig, E, hue, panels, x0, y0, pw, ph, gap):
    n = len(ROWS)
    for j, (title, key, mp, cards, xl) in enumerate(panels):
        x = x0 + j * (pw + gap)
        ax = axes_in(fig, x, y0, pw, ph)
        lo, hi = -0.46, 1.2
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.6, n - 0.4)
        ax.axhspan(n - 1.5, n - 0.42, color=hue, alpha=0.08, lw=0, zorder=0)
        for v in (0.5, 1.0):
            ax.axvline(v, color=GRID, lw=0.6, zorder=0)
        for i, (r, _) in enumerate(ROWS):
            kind = mp.get(r, r if r.startswith("B-") else None)
            v = E.get(f"{key} | {kind}") if kind else None
            y = n - 1 - i
            col = {"LS": hue, "other": TINT[hue], "neutral": CTRL}.get(r, SLATE)
            if v:
                ax.barh(y, v[0], height=0.62, color=col, lw=0, zorder=2)
                ax.plot(
                    [v[1], v[2]], [y, y], color=INK if r == "LS" else "#555b63", lw=0.8, solid_capstyle="butt", zorder=3
                )
                if abs(v[0]) < 0.02:  # a zero effect still needs a mark
                    ax.plot(v[0], y, "o", ms=2.6, color=col, mec="white", mew=0.3, zorder=4)
                if r == "LS":
                    ax.text(
                        max(v[2], 0) + 0.035,
                        y - 0.03,
                        f"{v[0]:.2f}",
                        va="center",
                        ha="left",
                        fontsize=7.4,
                        fontweight="bold",
                        color=INK,
                        zorder=5,
                    )
            else:  # not run
                ax.text(0.06, y - 0.03, "–", va="center", ha="left", fontsize=7, color=SLATE)
            if r in cards:
                cy = y0 + (y + 0.6) / (n + 0.2) * ph
                card(
                    fig,
                    x + 0.095,
                    cy,
                    cards[r],
                    {"LS": hue, "other": TINT[hue], "neutral": CTRL}[r],
                    "white" if r == "LS" else INK,
                )
        ax.axvline(0, color="#777777", lw=0.7, zorder=1)
        ax.set_title(title, fontsize=8.2, fontweight="bold", pad=3)
        ax.set_xlabel(xl, fontsize=6.8, color=MUTED, labelpad=1.5)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        plain(ax)
        if j == 0:
            for i, (r, lab) in enumerate(ROWS):
                fig.text(
                    x - 0.05,
                    y0 + (n - 1 - i + 0.6) / (n + 0.2) * ph - 0.004,
                    lab,
                    transform=fig.dpi_scale_trans,
                    ha="right",
                    va="center",
                    fontsize=7.4,
                    color=INK if i < 3 else MUTED,
                    fontweight="bold" if i == 0 else "normal",
                )


def curves(ax, xs, sers, hue, xt, xl, title, band):
    """Lines with direct labels; band = the two series whose gap is the effect of a personal description."""
    lines = {}
    for name, ys, col, ls, mk, lw in sers:
        px = [x for x, y in zip(xs, ys) if y is not None]
        py = [y for y in ys if y is not None]
        lines[name] = dict(zip(px, py))
        ax.plot(
            px,
            py,
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=3.6,
            mec="white",
            mew=0.5,
            zorder=4 if lw > 1.4 else 3,
            solid_capstyle="round",
        )
    a, b = (lines[k] for k in band)
    xx = [x for x in xs if x in a and x in b]
    ax.fill_between(xx, [a[x] for x in xx], [b[x] for x in xx], color=hue, alpha=0.13, lw=0, zorder=1)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(xs[0] - 0.18, xs[-1] + 0.18)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xticks(xs)
    ax.set_xticklabels(xt)
    ax.set_xlabel(xl, fontsize=6.8, color=MUTED, labelpad=1.5)
    ax.set_title(title, fontsize=8.2, fontweight="bold", pad=3)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    plain(ax)


def figure2(split):
    S = summary("rq2", split)
    E, Lv = S["effects"], S["levels"]
    fig = plt.figure(figsize=(W, 2.51))
    pw, gap, ph, x0 = 1.07, 0.11, 0.83, 1.07
    cx, cw = 4.88, 1.38
    ys = [1.505, 0.265]
    for (name, hue, panels), y0 in zip(FAMILIES, ys):
        # ribbon naming the mechanism, as the coloured headers of Figure 1
        fig.add_artist(
            FancyBboxPatch(
                (0.03, y0 - 0.02),
                0.13,
                ph + 0.18,
                boxstyle="round,pad=0,rounding_size=0.03",
                fc=hue,
                ec="none",
                transform=fig.dpi_scale_trans,
                zorder=2,
            )
        )
        fig.text(
            0.095,
            y0 + ph / 2 + 0.07,
            name,
            transform=fig.dpi_scale_trans,
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color="white",
            zorder=3,
        )
        effects(fig, E, hue, panels, x0, y0, pw, ph, gap)

    def get(kind, conds, what):
        res = []
        for c in conds:
            v = next((Lv[f"{p}|{kind}|{c}"] for p in ("P1", "P4", "P8") if f"{p}|{kind}|{c}" in Lv), None)
            res.append(v[what][0] if v else None)
        return res

    dash, dot = (0, (3, 1.5)), (0, (1, 1.2))
    days = ["d0", "d1", "d7", "d21", "d60"]
    ax = axes_in(fig, cx, ys[0], cw, ph)
    xs = list(range(5))
    d0 = Lv["P1|LS|d0"]["recall"][0]  # personal descriptions share the untouched day-0 state
    fast, slow = get("LS@F-fast", days, "recall"), get("LS@F-slow", days, "recall")
    fast[0], slow[0] = d0, d0
    curves(
        ax,
        xs,
        [
            ("base", get("B-prompt", days, "recall"), SLATE, dot, "D", 1.1),
            ("neutral", get("LS-F0", days, "recall"), "#a3a9b1", dash, "s", 1.1),
            ("slow", slow, TINT[BLUE], "-", "^", 1.3),
            ("fast", fast, DARK[BLUE], "-", "v", 1.3),
            ("LS", get("LS", days, "recall"), BLUE, "-", "o", 1.8),
        ],
        BLUE,
        ["0", "1", "7", "21", "60"],
        "days since learning",
        "Recall over time",
        ("slow", "fast"),
    )
    ax.text(1.62, 0.62, "“I forget\nfast”", fontsize=6.8, color=INK, ha="right", va="center", linespacing=0.9)
    ax.text(3.16, 0.825, "“it stays\nwith me”", fontsize=6.8, color=INK, ha="left", va="center", linespacing=0.9)
    ax.legend(
        [
            Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=3.6, mec="white", mew=0.5),
            Line2D([], [], color="#a3a9b1", lw=1.1, ls=dash, marker="s", ms=3.6, mec="white", mew=0.5),
            Line2D([], [], color=SLATE, lw=1.1, ls=dot, marker="D", ms=3.6, mec="white", mew=0.5),
        ],
        ["LearnSim", "neutral card", "B-prompt"],
        loc="lower left",
        bbox_to_anchor=(0.0, -0.03),
        frameon=False,
        fontsize=6.8,
        handlelength=2.1,
        handletextpad=0.5,
        labelspacing=0.12,
        borderpad=0.2,
    )
    conds = ["generic", "targeted", "targeted+bare", "targeted+bare+refutation"]
    ax = axes_in(fig, cx, ys[1], cw, ph)
    xs = list(range(4))
    curves(
        ax,
        xs,
        [
            ("base", get("B-prompt", conds, "mis"), SLATE, dot, "D", 1.1),
            ("neutral", get("LS-W0", conds, "mis"), "#a3a9b1", dash, "s", 1.1),
            ("hard", get("LS@W-resistant", conds, "mis"), DARK[ORANGE], "-", "P", 1.3),
            ("LS", get("LS", conds, "mis"), ORANGE, "-", "o", 1.8),
        ],
        ORANGE,
        ["0", "1", "2", "3"],
        "corrections after generic feedback",
        "Misconception use",
        ("hard", "LS"),
    )
    ax.text(1.98, 0.385, "“hard to\nconvince”", fontsize=6.8, color=INK, ha="left", va="center", linespacing=0.9)
    save(fig, "figure2")


# ------------------------------------------------------------------ Figure 3
def two_models(fig, Es, x0, y0, w, h):
    """Es: the effects with each student LLM"""
    ax = axes_in(fig, x0, y0, w, h)
    ys = []
    rows = [(hue, *p) for _, hue, panels in FAMILIES for p in panels]
    for i, (hue, title, key, mp, cards, _) in enumerate(rows):
        y = i * 1.0 + (0.16 if i > 2 else 0)
        ys.append(y)
        for m, E in enumerate(Es):
            yy = y + (-0.19 if m == 0 else 0.19)
            v, c = E[f"{key} | {mp['LS']}"], E[f"{key} | {mp['neutral']}"]
            bs = [E.get(f"{key} | {mp.get(b, b)}") for b in C.BASELINES]
            b = max((x[0] for x in bs if x), default=None)
            ax.plot([c[0], v[0]], [yy, yy], color=TINT[hue], lw=2.6 if m == 0 else 1.5, solid_capstyle="butt", zorder=2)
            ax.plot([v[1], v[2]], [yy, yy], color=INK, lw=0.6, zorder=3)
            ax.plot(c[0], yy, "o", ms=3.4, color="#9aa1aa", mec="white", mew=0.4, zorder=4)
            ax.plot(b, yy, "|", ms=5.2, color="#5d6670", mew=1.1, zorder=4)
            ax.plot(v[0], yy, "o", ms=5.2, color=hue if m == 0 else "white", mec=hue, mew=1.1, zorder=5)
            ax.text(
                v[2] + 0.018,
                yy + 0.02,
                f"{v[0]:.2f}",
                fontsize=6.8,
                va="center",
                ha="left",
                color=INK,
                fontweight="bold" if m == 0 else "normal",
            )
    # key, in the free corner right of the forgetting rows
    kx, ky, dy = 0.655, -0.10, 0.50
    for i, (m, lab) in enumerate(
        (("full", "DeepSeek"), ("open", "GLM-5.2"), ("ctrl", "neutral card"), ("base", "best baseline"))
    ):
        yy = ky + i * dy
        if m in ("full", "open"):  # one blue, one orange: the hue is the mechanism, the fill is the model
            for d, c in ((-0.011, BLUE), (0.011, ORANGE)):
                ax.plot(kx + d, yy, "o", ms=4.4, color=c if m == "full" else "white", mec=c, mew=0.9, zorder=6)
        elif m == "ctrl":
            ax.plot(kx, yy, "o", ms=3.4, color="#9aa1aa", mec="white", mew=0.4, zorder=6)
        else:
            ax.plot(kx, yy, "|", ms=5.2, color="#5d6670", mew=1.1, zorder=6)
        ax.text(kx + 0.035, yy + 0.02, lab, fontsize=6.8, va="center", ha="left", color=INK, zorder=6)
    ax.set_xlim(-0.09, 0.93)
    ax.set_ylim(5.66, -0.5)
    ax.axvline(0, color="#777777", lw=0.7, zorder=1)
    for v in (0.25, 0.5, 0.75):
        ax.axvline(v, color=GRID, lw=0.6, zorder=0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    plain(ax)
    ax.set_xlabel("effect size", fontsize=6.8, color=MUTED, labelpad=1.2)
    for (hue, title, key, mp, cards, _), y in zip(rows, ys):
        cy = y0 + (5.66 - y) / 6.16 * h
        card(fig, x0 - 0.10, cy, cards["LS"], hue)
        fig.text(
            x0 - 0.21,
            cy - 0.004,
            title,
            transform=fig.dpi_scale_trans,
            ha="right",
            va="center",
            fontsize=7.6,
            color=INK,
        )


STYLE = {
    "B-prompt": ("#a9afb7", (0, (1, 1.2)), "D", 1.0),
    "B-prompt-free": ("#a9afb7", (0, (3, 1.5)), "s", 1.0),
    "B-cardprompt": ("#a9afb7", (0, (5, 1.2, 1, 1.2)), "v", 1.0),
    "B-mem": ("#5d6670", "-", "P", 1.4),
}


def over_time(fig, x0, y0, w, h, L, track, hue, xs, xl, ylab, notes=(), kinds=tuple(STYLE)):
    """LearnSim in the hue of the mechanism with its 95% band; the baselines in `kinds` in grey."""
    ax, px = axes_in(fig, x0, y0, w, h), list(range(len(xs)))
    get = lambda k: [L[f"{track} | {k}"][str(x)] for x in xs]
    for k in kinds:
        col, ls, mk, lw = STYLE[k]
        ax.plot(
            px,
            [v[0] for v in get(k)],
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=3.6 if mk == "P" else 2.8,
            mec="white",
            mew=0.4,
            zorder=3 if k == "B-mem" else 2,
        )
    v = get("LearnSim")
    ax.fill_between(px, [a[1] for a in v], [a[2] for a in v], color=hue, alpha=0.13, lw=0, zorder=1)
    ax.plot(px, [a[0] for a in v], color=hue, lw=1.8, marker="o", ms=4.0, mec="white", mew=0.5, zorder=4)
    ax.text(
        px[-1] - 0.05,
        v[-1][0] + (0.075 if track == "generic" else -0.085),
        f"{v[-1][0]:.2f}",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="bottom" if track == "generic" else "top",
        color=INK,
        zorder=5,
    )
    for x, y, text, kw in notes:
        ax.text(x, y, text, fontsize=6.8, color=INK, va="center", ha="center", zorder=5, **kw)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.2, len(xs) - 0.8)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"] if ylab else [])
    ax.set_xticks(px)
    ax.set_xticklabels(xs)
    ax.set_xlabel(xl, fontsize=6.8, color=MUTED, labelpad=1.2)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    plain(ax)


def figure3(split):
    other = C.RUNS.parent / os.environ.get("LEARNSIM_REPLICATION", "glm-5.2")
    L = C.read(C.RUNS / f"long/{split}_summary.json")
    if not L or not (other / f"rq2/{split}_summary.json").exists():
        print(
            f"figure3 skipped: it needs the long sequences and rq2 of a second student model in {other.relative_to(C.ROOT)}"
        )
        return
    fig = plt.figure(figsize=(W, 1.52))
    y0, h = 0.265, 1.08
    two_models(fig, [summary("rq2", split, run)["effects"] for run in (C.RUNS, other)], 0.86, y0, 2.36, h)
    bold = {"fontweight": "bold"}
    over_time(
        fig,
        3.62,
        y0,
        1.22,
        h,
        L,
        "generic",
        ORANGE,
        [0, 1, 2, 4, 6, 8],
        "generic messages received",
        True,
        [(3.0, 0.17, "B-mem", {}), (1.6, 0.965, "LearnSim", bold)],
        kinds=("B-mem",),
    )
    over_time(
        fig,
        5.02,
        y0,
        1.22,
        h,
        L,
        "know",
        BLUE,
        [0, 1, 7, 21, 45, 90],
        "days without study",
        False,
        [(3.6, 0.835, "all baselines", {}), (1.5, 0.50, "LearnSim", bold)],
    )
    for x, letter, title in (
        (0.03, "a", "Same effects on a second model"),
        (3.40, "b", "Misconception use"),
        (5.0, "c", "Recall"),
    ):
        for dx, text, size in ((0, letter, 9), (0.12, title, 8.2)):
            fig.text(
                x + dx,
                1.435,
                text,
                transform=fig.dpi_scale_trans,
                fontsize=size,
                fontweight="bold",
                va="center",
                color=INK,
            )
    save(fig, "figure3")


def save(fig, name):
    out = C.RUNS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    print("wrote", (out / name).relative_to(C.ROOT), "(.pdf, .png)")


def main():
    figures = {"figure2": figure2, "figure3": figure3}
    a = C.parser(__doc__, *figures).parse_args()
    for name in a.commands:
        figures[name](a.split)


if __name__ == "__main__":
    main()
