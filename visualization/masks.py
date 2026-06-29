"""Mask visualization helpers shared by analysis and preparation views."""

import numpy as np


def get_mask_display_bounds(mask, margin=10):
    """Return row/column bounds around nonzero mask pixels with a margin."""

    rows, cols = np.where(mask)
    if len(rows) == 0 or len(cols) == 0:
        return None
    row_min = max(0, int(rows.min()) - margin)
    row_max = min(mask.shape[0] - 1, int(rows.max()) + margin)
    col_min = max(0, int(cols.min()) - margin)
    col_max = min(mask.shape[1] - 1, int(cols.max()) + margin)
    return row_min, row_max, col_min, col_max


def apply_mask_zoom(ax, mask, margin=10):
    """Zoom a matplotlib axis to the nonzero mask bounds when possible."""

    bounds = get_mask_display_bounds(mask, margin=margin)
    if bounds is None:
        return
    row_min, row_max, col_min, col_max = bounds
    ax.set_xlim(col_min, col_max + 1)
    ax.set_ylim(row_max + 1, row_min)
