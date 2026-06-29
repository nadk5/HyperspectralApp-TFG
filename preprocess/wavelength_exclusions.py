"""Helpers for excluding wavelength ranges from computational analysis."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


_RANGE_PATTERN = re.compile(
    r"([-+]?\d+(?:\.\d+)?)\s*(?:-|:|to)\s*([-+]?\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def normalize_excluded_wavelength_ranges(ranges: Iterable[Sequence[float]] | None) -> list[tuple[float, float]]:
    normalized = []
    for item in ranges or []:
        if item is None or len(item) != 2:
            raise ValueError(f"Excluded wavelength range must be a pair: {item!r}")
        start, stop = float(item[0]), float(item[1])
        if not np.isfinite(start) or not np.isfinite(stop):
            raise ValueError(f"Excluded wavelength range contains a non-finite value: {item!r}")
        lo, hi = sorted((start, stop))
        normalized.append((lo, hi))
    normalized.sort(key=lambda pair: (pair[0], pair[1]))
    return normalized


def parse_excluded_wavelength_ranges(text: str | None) -> list[tuple[float, float]]:
    value = str(text or "").strip()
    if value == "":
        return []
    literal_value = value
    if not literal_value.startswith("["):
        literal_value = f"[{literal_value}]"
    try:
        parsed = ast.literal_eval(literal_value)
    except Exception:
        parsed = None
    if parsed is not None:
        if isinstance(parsed, tuple) and len(parsed) == 2 and all(isinstance(v, (int, float)) for v in parsed):
            return normalize_excluded_wavelength_ranges([parsed])
        if isinstance(parsed, list):
            ranges = []
            for item in parsed:
                if isinstance(item, (tuple, list)) and len(item) == 2:
                    ranges.append(item)
                else:
                    break
            else:
                return normalize_excluded_wavelength_ranges(ranges)

    matches = _RANGE_PATTERN.findall(value)
    if matches:
        return normalize_excluded_wavelength_ranges(matches)
    raise ValueError("Use ranges like 1350-1450 or 1350-1450, 1800-1950.")


def format_excluded_wavelength_ranges(ranges: Iterable[Sequence[float]] | None) -> str:
    normalized = normalize_excluded_wavelength_ranges(ranges)
    return ", ".join(f"{lo:g}-{hi:g}" for lo, hi in normalized)


def included_wavelength_mask(waves: Any, excluded_ranges: Iterable[Sequence[float]] | None) -> np.ndarray:
    waves = np.asarray(waves, dtype=float)
    include = np.ones(waves.shape, dtype=bool)
    for lo, hi in normalize_excluded_wavelength_ranges(excluded_ranges):
        include &= ~((waves >= lo) & (waves <= hi))
    if waves.size > 0 and not include.any():
        raise ValueError("Excluded wavelength ranges remove every wavelength band.")
    return include


def wavelength_exclusion_metadata(waves: Any, excluded_ranges: Iterable[Sequence[float]] | None) -> dict[str, Any]:
    waves = np.asarray(waves, dtype=float)
    ranges = normalize_excluded_wavelength_ranges(excluded_ranges)
    include = included_wavelength_mask(waves, ranges) if waves.size > 0 else np.ones(waves.shape, dtype=bool)
    return {
        "excluded_wavelength_ranges": [[float(lo), float(hi)] for lo, hi in ranges],
        "excluded_wavelength_mode": "inclusive_ranges",
        "total_band_count": int(waves.size),
        "included_band_count": int(include.sum()),
        "excluded_band_count": int((~include).sum()),
    }


def apply_included_wavelength_mask(values: Any, include_mask: Any | None) -> Any:
    if values is None:
        return None
    if include_mask is None:
        return values
    include = np.asarray(include_mask).astype(bool)
    if include.size == 0:
        return values
    return np.asarray(values)[include, ...]


def shade_excluded_wavelength_ranges(ax, waves=None, excluded_ranges=None, *, label="Excluded from analysis") -> None:
    ranges = normalize_excluded_wavelength_ranges(excluded_ranges)
    if not ranges:
        return
    wave_min = wave_max = None
    if waves is not None:
        waves = np.asarray(waves, dtype=float)
        if waves.size:
            wave_min = float(np.nanmin(waves))
            wave_max = float(np.nanmax(waves))
    label_added = False
    for lo, hi in ranges:
        shade_lo, shade_hi = lo, hi
        if wave_min is not None and wave_max is not None:
            shade_lo = max(shade_lo, wave_min)
            shade_hi = min(shade_hi, wave_max)
            if shade_hi < shade_lo:
                continue
        ax.axvspan(
            shade_lo,
            shade_hi,
            color="lightgrey",
            alpha=0.35,
            linewidth=0,
            zorder=0,
            label=label if not label_added else None,
        )
        label_added = True


__all__ = [
    "apply_included_wavelength_mask",
    "format_excluded_wavelength_ranges",
    "included_wavelength_mask",
    "normalize_excluded_wavelength_ranges",
    "parse_excluded_wavelength_ranges",
    "shade_excluded_wavelength_ranges",
    "wavelength_exclusion_metadata",
]
