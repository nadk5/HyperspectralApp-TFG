"""Shared visual style utilities for masks, clusters, and spectra."""

SPECTRUM_DISPLAY_MEAN = "mean"
SPECTRUM_DISPLAY_MODE = "mode"
SPECTRUM_DISPLAY_BOTH = "both"

# A compact, high-contrast categorical palette.  IDs wrap when more clusters
# exist than colors; clustering services can later avoid active color reuse.
CATEGORICAL_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#aec7e8",
    "#ffbb78",
    "#98df8a",
    "#ff9896",
    "#c5b0d5",
    "#c49c94",
    "#f7b6d2",
    "#c7c7c7",
    "#dbdb8d",
    "#9edae5",
)


def categorical_color(index: int) -> str:
    """Return a stable categorical color for a zero-based index."""

    return CATEGORICAL_COLORS[int(index) % len(CATEGORICAL_COLORS)]


def normalize_spectrum_display_mode(display_mode):
    if display_mode in {SPECTRUM_DISPLAY_MODE, "Mode only"}:
        return SPECTRUM_DISPLAY_MODE
    if display_mode in {SPECTRUM_DISPLAY_BOTH, "Mean + Mode"}:
        return SPECTRUM_DISPLAY_BOTH
    return SPECTRUM_DISPLAY_MEAN


def get_spectrum_style(stat_type, base_color):
    """Shared app-wide style for mean/mode spectra."""

    base_color = "C0" if base_color is None else base_color
    if stat_type == "mode":
        return {
            "color": base_color,
            # Render mode as sampled markers instead of a continuous curve so
            # it reads as a per-band statistic rather than a smooth signal.
            "linestyle": "None",
            "marker": "x",
            "markersize": 4.5,
            "markeredgewidth": 1.1,
            "alpha": 0.9,
        }
    return {
        "color": base_color,
        "linestyle": "-",
        "linewidth": 2.5,
        "alpha": 1.0,
    }
