"""Typed callback bundles passed from the app shell into toolbox panels.

Panels should call these intents instead of importing or mutating ``APP_STATE``.
The app shell still owns the callback implementations during this safe
incremental refactor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


Callback = Callable[..., object]


@dataclass(frozen=True, slots=True)
class DataActions:
    load_dataset: Callback


@dataclass(frozen=True, slots=True)
class MaskActions:
    create_mask: Callback
    edit_mask: Callback
    clear_mask: Callback
    save_mask: Callback


@dataclass(frozen=True, slots=True)
class PrepareActions:
    view_raw_spectra: Callback
    run_despiking: Callback
    run_clustering: Callback
    merge_clusters: Callback
    recluster_subset: Callback
    discard_clusters: Callback
    reset_working_subset: Callback
    reset_clustering: Callback
    set_selection_as_active_mask: Callback
    save_selection_as_mask: Callback
    update_selection_mask: Callback
    save_clustering_snapshot: Callback
    update_clustering_snapshot: Callback
    load_saved_clustering: Callback


@dataclass(frozen=True, slots=True)
class AnalysisActions:
    run_analysis: Callback


@dataclass(frozen=True, slots=True)
class ResultsActions:
    save_analysis_run: Callback
    download_report: Callback
    open_output_folder: Callback


__all__ = [
    "AnalysisActions",
    "DataActions",
    "MaskActions",
    "PrepareActions",
    "ResultsActions",
]
