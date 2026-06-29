"""Shared names for app modes and state keys.

The current app stores runtime state in ``APP_STATE``. These constants provide
one stable vocabulary for that shared state.
"""

WORKFLOW_MODE_NEW = "new"
WORKFLOW_MODE_REVIEW_ANALYSIS = "review_analysis"

SPECTRA_SOURCE_RAW = "raw"
SPECTRA_SOURCE_CORRECTED = "corrected"

ANALYSIS_TARGET_MASK = "mask"
ANALYSIS_TARGET_CLUSTERS = "clusters"
ANALYSIS_TARGET_WHOLE_IMAGE = "whole_image"

MASK_MODE_ORIGINAL = "original"
MASK_MODE_BUFFERED = "buffered"
MASK_MODE_WHOLE_IMAGE = "whole_image"

SPECTRUM_DISPLAY_MEAN = "mean"
SPECTRUM_DISPLAY_MODE = "mode"
SPECTRUM_DISPLAY_BOTH = "both"
