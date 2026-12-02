r"""metachow plotting helpers for matplotlib.

    import metachow as mc
    mc.use()                          # apply metachow.mplstyle + register the colormaps
    ax.plot(x, y)                     # categorical cycle: 7 colours x 7 markers, then dashed
    mc.set_palette("alt", ax=ax2)     # second categorical set (6) for another variable / panel
    s, l = mc.pair(0)                 # paired set: same hue, strong + light, for two-level groups
    ax.plot(x, y_exp, **s); ax.plot(x, y_sim, **l)
    colors = mc.sequential(5)         # 5 ordered colours (e.g. concentrations), light -> dark
    colors = mc.sequential(6, hue="ochre")  # a second ordered variable gets its own hue (RAMP_ORDER)
    mc.ordered_key(ax, colors, "25", "38", "T", "°C")  # strip legend for an ordered family
    ax.imshow(z, cmap="metachow")     # sequential map;  "metachow-div" for signed data
    mc.highlight(ax, line)            # grey out everything except one line, drawn in seal
    ax.set_ylabel(mc.axlabel(r"\Delta f", "Hz", "Frequency shift"))  # Frequency shift $\Delta f$ [Hz]
    mc.save_panel(draw, "fig2_a")     # one panel -> pdf/svg/png with a fixed plot-area size
    mc.tidy(fig)                      # ~5 labelled ticks per axis + minor ticks (save_panel does it)
    mc.use(context="poster")          # or "slides": fonts, lines, ticks scaled for reading distance

Colours are the tokens of the metachow design system (light theme).
"""
from __future__ import annotations

import os
import re
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.ticker import AutoLocator, AutoMinorLocator, MaxNLocator

cm = 1 / 2.54  # centimetre in inches: figsize=(8 * mc.cm, 6 * mc.cm)

# --- tokens -----------------------------------------------------------------
PAPER, PAPER_RAISED, LINE = "#f6f5f1", "#ffffff", "#d9d6cd"
INK, INK_MUTED = "#18202b", "#5a6472"
SKY, SKY_SOFT, SEAL = "#1d5ea8", "#dfeaf7", "#b5352a"

# Categorical: order matters. The first four stay apart under every colour-vision
# simulation; all seven stay apart under red-green deficiency (CAM02-UCS dE >= 12).
CATEGORICAL = {
    "sky":   "#1d5ea8",
    "ochre": "#c47c0c",
    "teal":  "#0f7a67",
    "plum":  "#c0619f",
    "ink":   "#18202b",
    "azure": "#3e98d6",
    "umber": "#7d4f26",
}
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

# Second categorical set: for a second, independent category in another panel of the same
# figure (panel a = gases in "main", panel b = devices in "alt"). Hues avoid the main set
# (nearest main colour dE >= 13). Six colours; all six stay apart under red-green deficiency
# (dE >= 8), the first four under every simulation (dE >= 15).
ALT = {
    "violet": "#5b46a3",
    "moss":   "#4f7a2a",
    "wine":   "#7f2e4a",
    "cyan":   "#1f8ea2",
    "olive":  "#8c8a1f",
    "stone":  "#7a7f87",
}

# Paired set: four hue families, each a strong and a light member of the same hue, for
# two-level grouping (experiment / simulation, before / after, sample x condition). The
# light member is ~1.9:1 on white: use it dashed, as hollow markers, or as a fill (bars, bands).
PAIRED = [
    ("sky",   "#1d5ea8", "#8fc5ff"),
    ("ochre", "#a8660a", "#f7ac54"),
    ("teal",  "#0f7a67", "#80d2bd"),
    ("plum",  "#9c3f80", "#f5a8d7"),
]

PALETTES = {"main": list(CATEGORICAL.values()), "alt": list(ALT.values())}
# The three-series emphasis scheme used on the web: measured / reference / the one to look at.
EMPHASIS = {"measured": SKY, "reference": INK, "highlight": SEAL}
CONTEXT = "#b9bec5"  # grey for de-emphasised series in highlight()


def _ucs_ramp(stops, n=256, name="ramp"):
    """Interpolate colour stops evenly in CAM02-UCS if colorspacious is installed, else in sRGB."""
    try:
        from colorspacious import cspace_convert
        pts = np.array([cspace_convert(to_rgb(c), "sRGB1", "CAM02-UCS") for c in stops])
        t = np.linspace(0, 1, len(stops))
        tt = np.linspace(0, 1, n)
        ucs = np.stack([np.interp(tt, t, pts[:, i]) for i in range(3)], axis=1)
        rgb = np.clip(cspace_convert(ucs, "CAM02-UCS", "sRGB1"), 0, 1)
        return ListedColormap(rgb, name=name)
    except ImportError:
        return LinearSegmentedColormap.from_list(name, stops, N=n)


SEQUENTIAL_STOPS = ["#eef3f9", "#9cc3e8", "#3e98d6", "#1d5ea8", "#18202b"]
# Diverging: sky -> white -> seal. The intermediate stops keep CAM02-UCS chroma high until close
# to zero (28 / 26 / 21 at 10 / 20 / 30 % from the ends) so small signed values still read as
# blue or red, not grey; the centre is white (paper-raised), so 0 matches the page.
DIVERGING_STOPS = ["#1d5ea8", "#3e98d6", "#a6d0f2", "#ffffff", "#f6b09e", "#dc5f48", "#b5352a"]

cmap_seq = _ucs_ramp(SEQUENTIAL_STOPS, name="metachow")
cmap_div = _ucs_ramp(DIVERGING_STOPS, name="metachow-div")


def _hue_ramp(c, name, j_light=95, j_dark=20, light_chroma=0.12, dark_chroma=0.55, n=256):
    """Single-hue sequential map through colour c: lightness falls evenly from j_light to j_dark
    (CAM02-UCS J'), chroma peaks at c. Equal lightness steps make n samples equally distinct."""
    try:
        from colorspacious import cspace_convert
        J0, a0, b0 = cspace_convert(to_rgb(c), "sRGB1", "CAM02-UCS")
        pts = []
        for J in np.linspace(j_light, j_dark, n):
            if J >= J0:
                k = light_chroma + (1 - light_chroma) * (j_light - J) / (j_light - J0)
            else:
                k = 1 + (dark_chroma - 1) * (J0 - J) / (J0 - j_dark)
            pts.append([J, a0 * k, b0 * k])
        rgb = np.clip(cspace_convert(np.array(pts), "CAM02-UCS", "sRGB1"), 0, 1)
        return ListedColormap(rgb, name=name)
    except ImportError:
        c = np.array(to_rgb(c))
        light, dark = c * 0.12 + 0.88, c * 0.45 + np.array(to_rgb(INK)) * 0.55
        return LinearSegmentedColormap.from_list(name, [light, c, dark], N=n)


# Sequential ramps, one hue each. When a figure shows several ordered variables (temperature
# in one panel, activity in another, thickness in a third), give each variable its own ramp so
# a reader never takes two different quantities for the same one. Use them in RAMP_ORDER:
# every pair among the first three stays apart under all colour-vision simulations
# (CAM02-UCS dE >= 10 between mid tones); teal is the fourth (weak against sky for tritan);
# plum only next to ochre (it merges with sky and ink under red-green deficiency).
# Six samples (lo=0.35) are ~10 dE apart in every ramp.
RAMPS = {
    "sky": cmap_seq,                                   # = "metachow"; also the default image map
    "ochre": _hue_ramp(CATEGORICAL["ochre"], "metachow-ochre"),
    "ink": _ucs_ramp(["#eef0f2", "#7a828d", INK], name="metachow-ink"),
    "teal": _hue_ramp(CATEGORICAL["teal"], "metachow-teal"),
    "plum": _hue_ramp(CATEGORICAL["plum"], "metachow-plum"),
}
RAMP_ORDER = ["sky", "ochre", "ink", "teal", "plum"]


def cycle(name="main"):
    """The property cycle for a categorical palette: each colour with its own marker, solid,
    then the same pairs dashed. main gives 14 distinct series, alt 12."""
    from cycler import cycler
    cols = PALETTES[name]
    return cycler(linestyle=["-", "--"]) * (cycler(color=cols) + cycler(marker=MARKERS[:len(cols)]))


def set_palette(name="main", ax=None):
    """Switch the categorical palette for one Axes (ax=...) or, without ax, for every new Axes."""
    if ax is not None:
        ax.set_prop_cycle(cycle(name))
    else:
        mpl.rcParams["axes.prop_cycle"] = cycle(name)


def pair(i):
    """Plot kwargs for paired family i (0-3): (strong, light). Both share the family's marker;
    strong is solid with filled markers, light is dashed with hollow markers.
        s, l = mc.pair(0); ax.plot(x, y_exp, **s); ax.plot(x, y_sim, **l)
    For fills use the colours directly: mc.PAIRED[i][1] (strong) / [2] (light)."""
    _, strong, light = PAIRED[i]
    m = MARKERS[i]
    return (dict(color=strong, marker=m, linestyle="-", markerfacecolor=strong, markeredgecolor=strong),
            dict(color=light, marker=m, linestyle="--", markerfacecolor="white", markeredgecolor=light,
                 markeredgewidth=1.0))


def register():
    """Register 'metachow', 'metachow-div', 'metachow-ochre', 'metachow-ink', 'metachow-teal',
    'metachow-plum' and their '_r' versions with matplotlib."""
    for cm in (cmap_seq, cmap_div, *[RAMPS[k] for k in RAMP_ORDER[1:]]):
        for c in (cm, cm.reversed()):
            if c.name not in mpl.colormaps:
                mpl.colormaps.register(c)


FRAMES = {  # frame="box" is the style default; "open" drops the top/right spines and turns ticks out
    "box": {"axes.spines.top": True, "axes.spines.right": True,
            "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True},
    "open": {"axes.spines.top": False, "axes.spines.right": False,
             "xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False},
}


MATH = {  # math font choices for use(math=...)
    "stix": {"mathtext.fontset": "stix"},          # Times-like, as in most journals (default)
    "cm": {"mathtext.fontset": "cm"},              # Computer Modern, as in default LaTeX
    "stixsans": {"mathtext.fontset": "stixsans"},  # a real sans math face, lighter than Inter
    "sans": {"mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
             "mathtext.bf": "Inter:bold", "mathtext.sf": "Inter", "mathtext.fallback": "stixsans"},
}


# Output contexts. Sizes come from reading distance: text must subtend the same angle as 7 pt
# tick labels read at 40 cm. Poster panels are read at ~1.5 m (x3.6), slides projected
# (16 cm figure on a 34 cm slide, 2.5 m screen, last row ~8 m: x2.6). Each context scales every
# font, line, marker and tick by `scale`, sets a default figure size and thins ticks further.
CONTEXTS = {
    "paper":  {"scale": 1.0, "figsize_cm": (8.9, 6.6), "ticks": 5},
    "slides": {"scale": 2.6, "figsize_cm": (16, 11.5), "ticks": 4},
    "poster": {"scale": 3.6, "figsize_cm": (26, 19), "ticks": 4},
}
_SCALED = ["font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize",
           "legend.fontsize", "lines.linewidth", "lines.markersize", "lines.markeredgewidth",
           "axes.linewidth", "grid.linewidth", "axes.labelpad", "errorbar.capsize",
           "xtick.major.size", "ytick.major.size", "xtick.minor.size", "ytick.minor.size",
           "xtick.major.width", "ytick.major.width", "xtick.minor.width", "ytick.minor.width",
           "xtick.major.pad", "ytick.major.pad", "savefig.pad_inches"]
_state = {"context": "paper"}


def _apply_context(name):
    ctx = CONTEXTS[name]
    k = ctx["scale"]
    for key in _SCALED:
        mpl.rcParams[key] = mpl.rcParams[key] * k
    w, h = ctx["figsize_cm"]
    mpl.rcParams["figure.figsize"] = (w * cm, h * cm)
    # posters: figures sit on the poster's own background, no white box around each one
    mpl.rcParams["savefig.transparent"] = name == "poster"
    if name == "poster":
        mpl.rcParams["axes.facecolor"] = "none"
    _state["context"] = name


def use(*extra, palette="main", frame="box", math="stix", context="paper"):
    """Apply metachow.mplstyle (looked up next to this file), register the colormaps,
    make 'metachow' the default image colormap, and set the categorical palette
    ("main" or "alt"). frame="box" (default): all four spines, ticks in on every side;
    frame="open": left + bottom axes only, ticks out. math: "stix" (default, matches
    Times-set papers), "cm" (matches default LaTeX), "stixsans" or "sans" (Inter).
    context: "paper" (default), "slides" or "poster" scales fonts, lines and ticks for the
    reading distance and sets the default figure size. Extra styles are applied last."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "metachow.mplstyle")
    plt.style.use([path if os.path.exists(path) else "metachow"])
    mpl.rcParams.update(FRAMES[frame])
    mpl.rcParams.update(MATH[math])
    # Math as in LaTeX: letters italic, digits and capital Greek upright. matplotlib >= 3.11 needs
    # "normal" for this (its "it" sets digits italic too); up to 3.10 the default "it" already does
    # it and "normal" is rejected. So it is set here, only where accepted, not in the style file.
    try:
        mpl.rcParams["mathtext.default"] = "normal"
    except (ValueError, KeyError):
        pass
    _apply_context(context)
    if extra:
        plt.style.use(list(extra))
    register()
    mpl.rcParams["image.cmap"] = "metachow"
    if palette != "main":
        set_palette(palette)


_SUP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")
_SUB = str.maketrans("0123456789-+", "₀₁₂₃₄₅₆₇₈₉₋₊")
_UNIT_NAMES = {r"\mu": "µ", r"\Omega": "Ω", r"\AA": "Å", r"\cdot": "·", r"\circ": "°", r"\degree": "°"}


def _unit(u):
    r"""Units are set in the text face, whatever the math font: "mol m^{-2}" -> "mol m⁻²",
    "\mu m" -> "µm", "s^-1" -> "s⁻¹". Anything that cannot be written as plain text
    (a letter in an exponent, a fraction) falls back to upright math."""
    v = u
    for k, ch in _UNIT_NAMES.items():
        v = re.sub(re.escape(k) + r"(?![A-Za-z])\s?", ch, v)
    v = re.sub(r"\^\{([0-9+-]+)\}|\^([0-9+-]+)", lambda m: (m.group(1) or m.group(2)).translate(_SUP), v)
    v = re.sub(r"_\{([0-9+-]+)\}|_([0-9+-]+)", lambda m: (m.group(1) or m.group(2)).translate(_SUB), v)
    if re.search(r"[\^_\\{}]", v):
        return "$\\mathrm{" + u.replace(" ", "\\,") + "}$"
    return v


def axlabel(symbol=None, unit=None, name=None):
    r"""Axis label in the form  [name] $symbol$ [unit].
    symbol is LaTeX without dollars (set in the math font, STIX by default); unit is plain
    text or LaTeX-ish and is always set upright in the text face; unit=None for
    dimensionless quantities (no brackets).
        axlabel(r"\Delta f", "Hz")                     -> $\Delta f$ [Hz]
        axlabel("t", "s", "Time")                      -> Time $t$ [s]
        axlabel(r"\Gamma", "mol m^{-2}")               -> $\Gamma$ [mol m⁻²]
        axlabel("d", r"\mu m")                         -> $d$ [µm]
        axlabel(r"\Delta f / f_0", None)               -> $\Delta f / f_0$
        axlabel(None, "a.u.", "Intensity")             -> Intensity [a.u.]
    Write degrees as plain text: axlabel("T", "°C") -> $T$ [°C]."""
    parts = []
    if name:
        parts.append(name)
    if symbol:
        parts.append(f"${symbol}$")
    if unit:
        parts.append(f"[{_unit(unit)}]")
    return " ".join(parts)


PANEL = {"size": (8, 6), "margins": (1.5, 0.3, 0.4, 1.2)}  # paper panel, cm


def save_panel(draw_fn, name, outdir=None, size=None, margins=None,
               formats=("pdf", "svg", "png"), dpi=500, transparent=True):
    """Draw one panel into its own figure and save it as name.<ext> for each format.

    size is the figure in cm; margins = (left, right, top, bottom) in cm. Both default to the
    paper panel (8 x 6 cm) scaled by the current context, e.g. 28.8 x 21.6 cm for a poster
    (dpi is lowered so a poster png stays near 300 dpi at print size). The axes box is
    placed at those fixed margins instead of an automatic layout, so every panel saved with
    the same size/margins has an identical plot area and they line up when composited in
    Inkscape. Widen `left` if long tick labels get clipped. draw_fn(ax) fills the Axes.
    Returns the path without extension."""
    if outdir is None:
        outdir = os.path.join(os.getcwd(), "output")
    os.makedirs(outdir, exist_ok=True)
    k = CONTEXTS[_state["context"]]["scale"]
    W, H = size if size is not None else tuple(v * k for v in PANEL["size"])
    l, r, t, b = margins if margins is not None else tuple(v * k for v in PANEL["margins"])
    if size is None and k > 1 and dpi == 500:
        dpi = 300
    # No automatic layout and no tight bbox, both for the whole draw-and-save: either would
    # move or crop each panel differently and break the alignment between panels.
    with mpl.rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False,
                         "savefig.bbox": "standard"}):
        fig = plt.figure(figsize=(W * cm, H * cm))
        ax = fig.add_axes([l / W, b / H, (W - l - r) / W, (H - t - b) / H])
        draw_fn(ax)
        tidy(ax)
        _check_clipping(fig, (l, r, t, b), name)
        for ext in formats:
            fig.savefig(os.path.join(outdir, f"{name}.{ext}"), format=ext, dpi=dpi,
                        transparent=transparent)
    plt.close(fig)
    return os.path.join(outdir, name)


def _check_clipping(fig, margins, name):
    """Warn (with the margin needed) when text such as label_ends() labels or tick labels runs
    off the figure. The panel is not resized: that would break alignment with other panels."""
    import warnings
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())  # inches; only what is actually drawn
    w_in, h_in = fig.get_size_inches()
    over = {"left": -bb.x0, "right": bb.x1 - w_in, "bottom": -bb.y0, "top": bb.y1 - h_in}
    idx = {"left": 0, "right": 1, "top": 2, "bottom": 3}
    need = {k: round(margins[idx[k]] + v * 2.54 + 0.1, 1) for k, v in over.items() if v > 0.01}
    if need:
        warnings.warn(f"{name}: text runs off the panel; widen margins to " +
                      ", ".join(f"{k}={v} cm" for k, v in need.items()) +
                      " (and use the same margins for every panel of the figure)", stacklevel=3)


def tidy(target, nx=None, ny=None, minor=True):
    """Thin out tick labels: at most nx / ny labelled intervals per axis on round steps
    (1, 2, 5 x 10^k; 2.5 is left out so labels read 0, 2, 4 rather than 2.5, 7.5), plus
    unlabelled minor ticks so the scale stays readable.
    target is a Figure, an Axes or a list of Axes. Only linear axes still on matplotlib's
    default locator are changed; locators you set yourself and log axes are left alone.
    nx / ny default to the context's tick count (5 for paper, 4 for slides and poster)."""
    n_default = CONTEXTS[_state["context"]]["ticks"]
    nx = n_default if nx is None else nx
    ny = n_default if ny is None else ny
    if hasattr(target, "get_axes"):
        axes = target.get_axes()
    elif isinstance(target, (list, tuple, np.ndarray)):
        axes = list(np.ravel(target))
    else:
        axes = [target]
    for ax in axes:
        for axis, n in ((ax.xaxis, nx), (ax.yaxis, ny)):
            if axis.get_scale() != "linear" or type(axis.get_major_locator()) is not AutoLocator:
                continue
            axis.set_major_locator(MaxNLocator(nbins=n, steps=[1, 2, 5, 10], min_n_ticks=3))
            if minor:
                axis.set_minor_locator(AutoMinorLocator())
    return target


def sequential(n, lo=0.35, hi=1.0, hue="sky"):
    """n ordered colours from a sequential ramp, light -> dark, skipping the palest end so lines
    stay visible. Use for series with a natural order: concentration, temperature, time.
    hue: "sky" (default), "ochre", "ink", "teal", "plum". One hue per ordered variable in a
    figure, taken in RAMP_ORDER: the first ordered variable sky, the second ochre, and so on;
    the same variable keeps its hue in every panel."""
    cm_ = RAMPS[hue]
    return [mpl.colors.to_hex(cm_(x)) for x in np.linspace(lo, hi, n)]


def ordered_key(ax, colors, lo, hi, symbol=None, unit=None, values=None, loc="best",
                fontsize=None, block=(5.0, 3.2)):
    r"""Legend for an ordered family of lines: a stepped colour strip with the end values,
        $T$ 25 [######] 38 °C
    instead of one legend row per line. colors are the lines' colours in order (from
    sequential()); lo / hi are the end labels as text ("25", "0.44"); symbol is LaTeX without
    dollars, unit is set like axlabel() units. values=[...] writes every value under its block
    instead (only when individual curves must be identified and there is room).
    loc: a legend location string, or "best" to take the corner / edge with the fewest data points
    under the key. Set the axis limits first; leave a free band (e.g. lower the y minimum) when
    the data fill the panel. Returns the key artist."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, VPacker, TextArea, DrawingArea
    from matplotlib.patches import Rectangle
    fs = fontsize or mpl.rcParams["legend.fontsize"]
    w, h = block
    k = CONTEXTS[_state["context"]]["scale"]
    w, h = w * k, h * k
    if values is not None:  # each block wide enough for its value (~0.6 em per character + gap)
        w = max(w, 0.85 * fs * 0.6 * max(len(str(v)) for v in values) + 2.5 * k)
    tp = dict(fontsize=fs, color=INK)
    strip = DrawingArea(w * len(colors), h, 0, 0)
    for i, c in enumerate(colors):
        strip.add_artist(Rectangle((i * w, 0), w, h, fc=c, ec="none"))
    u = f" {_unit(unit)}" if unit else ""
    head = [TextArea(f"${symbol}$", textprops=tp)] if symbol else []
    if values is None:
        items = head + [TextArea(str(lo), textprops=tp), strip, TextArea(f"{hi}{u}", textprops=tp)]
        child = HPacker(children=items, align="center", pad=0, sep=2.5 * k)
    else:
        labs = DrawingArea(w * len(colors), fs * 1.2, 0, 0)
        for i, v in enumerate(values):
            labs.add_artist(mpl.text.Text((i + 0.5) * w, 0, str(v), ha="center", va="baseline",
                                          fontsize=fs * 0.85, color=INK))
        col = VPacker(children=[strip, labs], align="center", pad=0, sep=1 * k)
        head = [TextArea(axlabel(symbol, unit), textprops=tp)] if (symbol or unit) else []
        child = HPacker(children=head + [col], align="center", pad=0, sep=2.5 * k)

    def make(where):
        return AnchoredOffsetbox(loc=where, child=child, frameon=False, borderpad=0.9, pad=0)

    if loc != "best":
        return ax.add_artist(make(loc))
    fig = ax.figure
    ax.get_xlim(); ax.get_ylim()  # apply any pending autoscaling before transforming the data
    renderer = fig.canvas.get_renderer()
    pts = []
    for ln in ax.get_lines():
        p = ln.get_transform().transform(ln.get_xydata())
        p = p[np.all(np.isfinite(p), axis=1)]
        if len(p) > 1:  # densify so segments that only pass through the key are counted
            seg = np.hypot(*np.diff(p, axis=0).T)
            s = np.concatenate([[0], np.cumsum(seg)])
            si = np.linspace(0, s[-1], max(2, int(s[-1] / 2)))
            p = np.column_stack([np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])])
        pts.append(p)
    for coll in ax.collections:
        offs = coll.get_offsets()
        if len(offs):
            pts.append(coll.get_offset_transform().transform(offs))
    pts = np.vstack(pts) if pts else np.empty((0, 2))
    best, best_n = None, None
    for where in ("lower right", "lower left", "upper right", "upper left", "lower center", "upper center"):
        art = ax.add_artist(make(where))
        bb = art.get_window_extent(renderer).expanded(1.15, 1.4)
        n = int(np.sum((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) &
                       (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1))) if len(pts) else 0
        art.remove()
        if best_n is None or n < best_n:
            best, best_n = where, n
        if n == 0:
            break
    if best_n:
        import warnings
        warnings.warn(f"ordered_key: every position covers data ({best_n} points at '{best}'); "
                      "leave a free band, e.g. extend the y limits", stacklevel=2)
    return ax.add_artist(make(best))


def highlight(ax, keep, color=SEAL, context=CONTEXT):
    """Grey out every line on ax except `keep` (a Line2D or a list of them), drawn in seal.
    The seal rule still applies: one highlighted thing per figure."""
    keep = keep if isinstance(keep, (list, tuple)) else [keep]
    for ln in ax.get_lines():
        if ln in keep:
            ln.set_color(color); ln.set_markerfacecolor(color); ln.set_markeredgecolor(color)
            ln.set_zorder(3)
        else:
            ln.set_color(context); ln.set_markerfacecolor(context); ln.set_markeredgecolor(context)
            ln.set_linewidth(min(ln.get_linewidth(), 1.0)); ln.set_zorder(2)


def label_ends(ax, dx=4, fontsize=None):
    """Write each line's label at its right end instead of a legend box."""
    for ln in ax.get_lines():
        lab = ln.get_label()
        if not lab or lab.startswith("_"):
            continue
        x, y = ln.get_xdata()[-1], ln.get_ydata()[-1]
        ax.annotate(lab, (x, y), xytext=(dx, 0), textcoords="offset points", va="center",
                    color=ln.get_color(), fontsize=fontsize or mpl.rcParams["legend.fontsize"],
                    annotation_clip=False)


register()
