"""Figure output for the toy demo (synthetic data only).

Uses matplotlib with the Agg backend when it is available. If matplotlib (or
numpy, which it needs) is missing, it falls back to a tiny PNG writer built on
the standard library, so the demo always produces results/figure.png.
"""


def _save_matplotlib(spec, path):
    """Draw the panels described in spec with matplotlib (900 x 540 px)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = spec["panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5, 4.5), dpi=120)
    if len(panels) == 1:
        axes = [axes]
    for ax, p in zip(axes, panels):
        for s in p["series"]:
            kind = s.get("kind", "line")
            if kind == "markers":
                ls = "none"
            else:
                ls = "--" if s.get("dash") else "-"
            mk = s.get("marker") if kind in ("markers", "both") else None
            ax.plot(s["x"], s["y"], color="%.2f" % s.get("gray", 0.0),
                    linestyle=ls, marker=mk, markerfacecolor="white",
                    markersize=5, linewidth=s.get("lw", 1.2),
                    label=s.get("label"))
        for h in p.get("hlines", []):
            ax.axhline(h, color="0.6", linestyle=":", linewidth=1.0)
        if p.get("xlog"):
            ax.set_xscale("log")
        if p.get("ylog"):
            ax.set_yscale("log")
        if "ylim" in p:
            ax.set_ylim(*p["ylim"])
        ax.set_xlabel(p.get("xlabel", ""), fontsize=8)
        ax.set_ylabel(p.get("ylabel", ""), fontsize=8)
        ax.set_title(p.get("title", ""), fontsize=8.5)
        ax.tick_params(labelsize=7)
        if any(s.get("label") for s in p["series"]):
            ax.legend(fontsize=6.5, loc=p.get("legend_loc", "best"))
    fig.suptitle(spec.get("title", ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_figure(spec, path):
    """Save the figure and return the name of the renderer that was used."""
    try:
        _save_matplotlib(spec, path)
        return "matplotlib"
    except Exception as exc:  # matplotlib missing or failing, use the fallback
        from png_fallback import draw_figure
        draw_figure(spec, path)
        return "built-in PNG writer (matplotlib unavailable: %s)" % type(exc).__name__
