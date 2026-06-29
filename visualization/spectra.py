"""Reusable spectral plotting helpers."""

import numpy as np

from .style import (
    SPECTRUM_DISPLAY_BOTH,
    SPECTRUM_DISPLAY_MEAN,
    SPECTRUM_DISPLAY_MODE,
    get_spectrum_style,
    normalize_spectrum_display_mode,
)


def _band_mode(values, bins=64):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    rounded = np.rint(values)
    if np.allclose(values, rounded):
        unique, counts = np.unique(rounded.astype(np.int64), return_counts=True)
        return float(unique[int(np.argmax(counts))])
    unique, counts = np.unique(values, return_counts=True)
    if unique.size <= 512 and int(counts.max()) > 1:
        return float(unique[int(np.argmax(counts))])
    hist, edges = np.histogram(values, bins=min(int(bins), max(8, int(np.sqrt(values.size)))))
    idx = int(np.argmax(hist))
    return float(0.5 * (edges[idx] + edges[idx + 1]))


def compute_mode_spectrum(spectra):
    spectra = np.asarray(spectra)
    if spectra.ndim != 2 or spectra.shape[1] == 0:
        raise ValueError("spectra must be a 2D array with at least one pixel/sample column.")
    return np.asarray([_band_mode(spectra[band, :]) for band in range(spectra.shape[0])], dtype=float)


def plot_spectrum_stat_curve(ax, waves, spectrum, entity_name, stat_type, base_color):
    style = get_spectrum_style(stat_type, base_color)
    label = f"{entity_name} - {'Mode' if stat_type == 'mode' else 'Mean'}"
    ax.plot(waves, spectrum, label=label, **style)


def plot_mean_mode_curves(
    ax,
    waves,
    entity_name,
    mean_spectrum,
    mode_spectrum=None,
    base_color="black",
    display_mode=SPECTRUM_DISPLAY_MEAN,
):
    display_mode = normalize_spectrum_display_mode(display_mode)
    if display_mode == SPECTRUM_DISPLAY_MODE:
        if mode_spectrum is None:
            mode_spectrum = mean_spectrum
        plot_spectrum_stat_curve(ax, waves, mode_spectrum, entity_name, "mode", base_color)
        return
    if display_mode == SPECTRUM_DISPLAY_BOTH:
        if mode_spectrum is None:
            mode_spectrum = mean_spectrum
        # Draw mode first so the solid mean remains visually dominant when the
        # two curves are very close or identical.
        plot_spectrum_stat_curve(ax, waves, mode_spectrum, entity_name, "mode", base_color)
    plot_spectrum_stat_curve(ax, waves, mean_spectrum, entity_name, "mean", base_color)
