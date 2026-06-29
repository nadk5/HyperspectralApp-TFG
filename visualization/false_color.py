"""False-color RGB image preparation helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np


FALSE_RGB_STRETCH_WORKERS = 8


def get_band_index(waves, target_nm):
    return int(np.argmin(np.abs(waves - target_nm)))


def percentile_stretch(img, p_low=2, p_high=98):
    img = img.astype(np.float32)
    out = np.zeros_like(img, dtype=np.float32)

    for i in range(img.shape[2]):
        band = img[:, :, i]
        lo = np.percentile(band, p_low)
        hi = np.percentile(band, p_high)

        if hi > lo:
            out[:, :, i] = np.clip((band - lo) / (hi - lo), 0, 1)
        else:
            out[:, :, i] = 0.0

    return out


def _stretch_chunk(chunk, lows, highs):
    stretched = np.zeros_like(chunk, dtype=np.float32)
    for i in range(chunk.shape[2]):
        lo = float(lows[i])
        hi = float(highs[i])
        if hi > lo:
            stretched[:, :, i] = np.clip((chunk[:, :, i] - lo) / (hi - lo), 0, 1)
        else:
            stretched[:, :, i] = 0.0
    return stretched


def percentile_stretch_parallel(img, p_low=2, p_high=98, max_workers=FALSE_RGB_STRETCH_WORKERS):
    img = img.astype(np.float32, copy=False)
    lows = np.array([np.percentile(img[:, :, i], p_low) for i in range(img.shape[2])], dtype=np.float32)
    highs = np.array([np.percentile(img[:, :, i], p_high) for i in range(img.shape[2])], dtype=np.float32)

    rows = img.shape[0]
    worker_count = max(1, min(int(max_workers), int(rows)))
    if worker_count == 1:
        return _stretch_chunk(img, lows, highs)

    boundaries = np.linspace(0, rows, worker_count + 1, dtype=int)
    row_chunks = [(boundaries[i], boundaries[i + 1]) for i in range(worker_count) if boundaries[i] < boundaries[i + 1]]
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        stretched_parts = list(executor.map(
            lambda bounds: _stretch_chunk(img[bounds[0]:bounds[1], :, :], lows, highs),
            row_chunks,
        ))
    return np.vstack(stretched_parts) if stretched_parts else np.zeros_like(img, dtype=np.float32)


def make_false_color_from_cube(cube_data, waves, r_nm=850, g_nm=750, b_nm=650):
    """
    cube_data shape = (bands, rows, cols)
    output rgb shape = (rows, cols, 3)
    """
    rgb = np.dstack([
        cube_data[get_band_index(waves, r_nm)],
        cube_data[get_band_index(waves, g_nm)],
        cube_data[get_band_index(waves, b_nm)],
    ]).astype(np.float32, copy=False)
    return percentile_stretch_parallel(rgb)


__all__ = [
    "FALSE_RGB_STRETCH_WORKERS",
    "get_band_index",
    "make_false_color_from_cube",
    "percentile_stretch",
    "percentile_stretch_parallel",
]
