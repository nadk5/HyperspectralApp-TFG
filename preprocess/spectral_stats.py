"""Reusable spectral statistics for masked hyperspectral data."""

import numpy as np

from visualization.spectra import compute_mode_spectrum


def extract_masked_spectra(cube, mask):
    """Return spectra as ``bands x pixels`` for a 3D cube and 2D boolean mask."""

    cube = np.asarray(cube)
    mask = np.asarray(mask, dtype=bool)
    if cube.ndim != 3:
        raise ValueError("cube must be shaped as bands x rows x cols.")
    if mask.shape != cube.shape[1:]:
        raise ValueError("mask shape must match cube spatial dimensions.")
    return cube[:, mask]


def mean_spectrum(spectra):
    """Compute the mean spectrum from a ``bands x pixels`` spectra matrix."""

    spectra = np.asarray(spectra)
    if spectra.ndim != 2 or spectra.shape[1] == 0:
        raise ValueError("spectra must be a 2D array with at least one pixel/sample column.")
    return np.nanmean(spectra, axis=1)


def euclidean_distance_from_reference(spectra, reference_spectrum):
    """Compute NaN-safe Euclidean distances from a reference spectrum."""

    spectra = np.asarray(spectra, dtype=np.float64)
    reference = np.asarray(reference_spectrum, dtype=np.float64).reshape(-1)
    if spectra.ndim != 2 or spectra.shape[1] == 0:
        raise ValueError("spectra must be a 2D array with at least one pixel/sample column.")
    if reference.shape[0] != spectra.shape[0]:
        raise ValueError("reference_spectrum must have the same band count as spectra.")

    valid_reference = np.isfinite(reference)
    if not valid_reference.any():
        return np.full(spectra.shape[1], np.nan, dtype=np.float64)

    diff = spectra[valid_reference] - reference[valid_reference, np.newaxis]
    finite_diff = np.isfinite(diff)
    squared = np.where(finite_diff, diff ** 2, 0.0)
    distances = np.sqrt(np.sum(squared, axis=0))
    has_valid_band = finite_diff.any(axis=0)
    distances[~has_valid_band] = np.nan
    return distances


def minmax_envelope(spectra):
    """Compute per-band minimum and maximum spectra."""

    spectra = np.asarray(spectra)
    if spectra.ndim != 2 or spectra.shape[1] == 0:
        raise ValueError("spectra must be a 2D array with at least one pixel/sample column.")
    return spectra.min(axis=1), spectra.max(axis=1)


def spectrum_summary(spectra, include_mode=True):
    """Return common spectral summaries for a ``bands x pixels`` matrix."""

    summary = {"mean": mean_spectrum(spectra)}
    if include_mode:
        summary["mode"] = compute_mode_spectrum(spectra)
    min_spectrum, max_spectrum = minmax_envelope(spectra)
    summary["min"] = min_spectrum
    summary["max"] = max_spectrum
    return summary
