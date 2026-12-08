# ruff: noqa: E501
"""Figures and equations, drawn by code from the records. Each function returns the path of the
image and the list of every text in it, so the build can run the name check on figure text too."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import values as vals  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#898781", "#0b0b0b"
FIG_W, FIG_H, DPI = 5.8, 4.4, 200

EQUATIONS = {
    "break_even": r"n^{*} = \frac{F}{c_{\mathrm{SU2}} - c_{\mathrm{model}}}",
    "transfer_error": (
        r"\varepsilon = \frac{\Vert\, u_{\mathrm{fine}} - u_{\mathrm{coarse}}\, \Vert}"
        r"{\Vert\, u_{\mathrm{coarse}}\, \Vert}"
    ),
    "drag_offset": r"\Delta C_D = C_D^{\mathrm{fine}} - C_D^{\mathrm{coarse}}",
    "padding_rule": r"P(N_J) = \frac{N_J - 1}{6}",
    "period_rule": r"P(N_J) = \mathrm{round}\left(\frac{3\,(N_J - 1)}{16}\right) - 1",
    "fourier_layer": (
        r"v_{l+1} = \sigma\left( W v_l + \mathcal{F}^{-1}\left( R \cdot \mathcal{F} v_l \right) \right)"
    ),
    "near_field": (
        r"e = \sqrt{\frac{\sum_i a_i \,\Vert q_i - q^{\mathrm{t}}_i \Vert^2}"
        r"{\sum_i a_i \,\Vert q^{\mathrm{t}}_i - q_\infty \Vert^2}}"
    ),
}


def _texts(fig):
    return [t.get_text() for t in fig.findobj(Text) if t.get_text().strip()]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.tick_params(labelsize=12)


def _save(fig, path):
    texts = _texts(fig)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path, texts


def equation(name, out):
    fig = plt.figure(figsize=(6, 1.2))
    fig.text(0.5, 0.5, f"${EQUATIONS[name]}$", fontsize=26, ha="center", va="center", color=INK)
    texts = _texts(fig)
    p = Path(out) / f"eq_{name}.png"
    fig.savefig(p, dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return p, texts


def _fig():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), constrained_layout=True)
    _style(ax)
    return fig, ax


def break_even(root, out):
    L = vals.Loader(root, {"costs"})
    c = L("costs")["costs"]
    n = np.linspace(0, 2000, 200)
    hr = 3600.0
    fig, ax = _fig()
    ax.plot(n, c["su2"]["per_cpu"] * n / hr, color=INK, label="SU2")
    for key, col, lab in (("fno", BLUE, "FNO"), ("pod", ORANGE, "POD")):
        ax.plot(n, (c[key]["fixed"] + c[key]["per"] * n) / hr, color=col, label=lab)
        be = c[key]["fixed"] / (c["su2"]["per_cpu"] - c[key]["per"])
        ax.plot([be], [c["su2"]["per_cpu"] * be / hr], "o", color=col)
    ax.set_xlabel("New cases", fontsize=13)
    ax.set_ylabel("Total cost (CPU hours)", fontsize=13)
    ax.legend(fontsize=12, frameon=False)
    return _save(fig, Path(out) / "fig_break_even.png")


def data_efficiency(root, out):
    L = vals.Loader(root, {"scores", "pad16"})
    s, p = L("scores"), L("pad16")
    ns = (64, 128, 256, 512, 896)
    fl = vals._test_in_mean(s["rows"], lambda r: r["method"] == "su2-256x97")[0]

    def ratio(rows, pick):
        return [vals._test_in_mean(rows, lambda r, n=n: pick(r, n))[0] / fl for n in ns]

    fig, ax = _fig()
    ax.plot(
        ns,
        ratio(s["rows"], lambda r, n: r["tag"] == f"fno-n{n}-s0"),
        "o-",
        color=BLUE,
        label="FNO, new padding",
    )
    ax.plot(
        ns,
        ratio(
            p["rows"],
            lambda r, n: r["variant"] == "s2"
            and r["seed"] == 0
            and r["n_train"] == n
            and r["method"] == "fno",
        ),
        "o--",
        color=GREEN,
        label="FNO, old padding",
    )
    ax.plot(
        ns, ratio(s["rows"], lambda r, n: r["tag"] == f"pod-n{n}"), "o-", color=ORANGE, label="POD"
    )
    ax.axhline(1.0, color=INK, lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("Training cases", fontsize=13)
    ax.set_ylabel("Near-field error, multiple of the floor", fontsize=13)
    ax.legend(fontsize=12, frameon=False)
    return _save(fig, Path(out) / "fig_data_efficiency.png")


def transfer_rows(root, out):
    L = vals.Loader(root, {"sweep"})
    g = [r for r in L("sweep")["records"] if r["group"] == "S2 fno-n896"]
    rows = sorted(int(k) for k in g[0]["rows"])
    sel = [r for r in rows if 12 <= r <= 22]
    fig, ax = _fig()
    for key, col, lab in (
        ("transfer", BLUE, "Transfer error"),
        ("near_field", ORANGE, "Near-field error"),
    ):
        ax.plot(
            sel,
            [np.mean([r["rows"][str(k)][key] for r in g]) for k in sel],
            "o-",
            color=col,
            ms=4,
            label=lab,
        )
    ax.set_xlabel("Padding rows on the 256x97 grid", fontsize=13)
    ax.set_ylabel("Relative error", fontsize=13)
    ax.legend(fontsize=12, frameon=False)
    return _save(fig, Path(out) / "fig_transfer_rows.png")


def drag_rows(root, out):
    L = vals.Loader(root, {"drag"})
    recs = L("drag")["records"]
    fig, ax = _fig()
    for k, (r, col) in enumerate(zip(recs, (BLUE, ORANGE, GREEN))):
        rs = sorted(int(x) for x in r["rows"])
        ax.plot(
            rs,
            [r["rows"][str(x)]["drag_offset_mean"]["subcritical"] for x in rs],
            "o-",
            color=col,
            ms=4,
            label=f"Model {k + 1}",
        )
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Padding rows on the 256x97 grid", fontsize=13)
    ax.set_ylabel("Drag offset (counts)", fontsize=13)
    ax.legend(fontsize=12, frameon=False)
    return _save(fig, Path(out) / "fig_drag_rows.png")


def wall_change(root, out):
    L = vals.Loader(root, {"drag"})
    recs = L("drag")["records"]
    fig, ax = _fig()
    for k, (r, col) in enumerate(zip(recs, (BLUE, ORANGE, GREEN))):
        c = r["change_16_to_17"]
        x = np.asarray(c["wall_x_mean"])
        d = np.asarray(c["wall_cp_mean_subcritical"])
        half = len(x) // 2
        ax.plot(x[:half], d[:half], color=col, label=f"Model {k + 1}")
        ax.plot(x[half:], d[half:], "--", color=col)
    ax.set_xlabel("Chord position (solid: lower, dashed: upper)", fontsize=13)
    ax.set_ylabel("Wall pressure change, old minus new", fontsize=13)
    ax.legend(fontsize=12, frameon=False, loc="lower center")
    return _save(fig, Path(out) / "fig_wall_change.png")


FIGURES = {
    "break_even": break_even,
    "data_efficiency": data_efficiency,
    "transfer_rows": transfer_rows,
    "drag_rows": drag_rows,
    "wall_change": wall_change,
}
