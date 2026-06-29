"""Small state-transition helpers for UI invalidation.

These helpers preserve the existing ``APP_STATE`` key layout while giving the
toolbox UI one place to express common invalidation semantics.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any


def invalidate_analysis(app_state: MutableMapping[str, Any]) -> None:
    if hasattr(app_state, "clear_analysis"):
        app_state.clear_analysis()
        return
    app_state["results_ready"] = False
    app_state["current_analysis_result"] = None
    app_state["current_analysis_results"] = None
    app_state["current_analysis_context"] = None
    app_state["current_analysis_run_id"] = None
    app_state["current_analysis_saved"] = False
    app_state["current_analysis_saved_meta"] = None
    app_state["current_analysis_saved_dir"] = None
    app_state["current_analysis_report_path"] = None
    app_state["last_export_dir"] = None
    app_state["last_export_file"] = None


def invalidate_preparation(app_state: MutableMapping[str, Any]) -> None:
    if hasattr(app_state, "clear_preparation"):
        app_state.clear_preparation()
        return
    app_state["corrected_cube_data"] = None
    app_state["spike_outlier_df"] = None
    app_state["correction_df"] = None
    app_state["robust_z"] = None
    app_state["last_prepare_result"] = None
    app_state["last_prepare_view"] = None
    app_state["prepare_started"] = False
    if app_state.get("spectra_mode") == "corrected":
        app_state["spectra_mode"] = "raw"
    invalidate_analysis(app_state)


def invalidate_clustering(app_state: MutableMapping[str, Any]) -> None:
    if hasattr(app_state, "clear_cluster_state"):
        app_state.clear_cluster_state(reset_mode=False)
        return
    app_state["cluster_state"] = None
    app_state["roi_mask"] = None
    app_state["cluster_label_map"] = None
    app_state["cluster_metadata"] = None
    app_state["cluster_names"] = None
    app_state["selected_clusters"] = []
    app_state["cluster_selection_ids"] = []
    app_state["visible_cluster_ids"] = []
    app_state["analysis_cluster_ids"] = []
    app_state["cluster_mean_spectra"] = None
    app_state["cluster_mode_spectra"] = None


def set_active_mask(app_state: MutableMapping[str, Any], mask: Any, label: str | None, dirty: bool) -> None:
    if hasattr(app_state, "set_base_mask"):
        app_state.set_base_mask(mask, source="loaded", name=label, dirty=dirty)
        return
    app_state["base_mask"] = mask
    app_state["full_mask"] = mask
    app_state["current_mask_name"] = label
    app_state["mask_dirty"] = bool(dirty)
    app_state["active_mask_mode"] = "original"
    app_state["mask_selection_mode"] = "manual"


def set_active_analysis_result(
    app_state: MutableMapping[str, Any],
    result: Any,
    export_result: Any,
    context: Any,
    *,
    run_id: str | None = None,
    saved: bool = False,
    saved_meta: dict[str, Any] | None = None,
    saved_dir: str | None = None,
    report_path: str | None = None,
) -> None:
    if hasattr(app_state, "set_active_analysis_result"):
        app_state.set_active_analysis_result(
            result,
            export_result,
            context,
            run_id=run_id,
            saved=saved,
            saved_meta=saved_meta,
            saved_dir=saved_dir,
            report_path=report_path,
        )
        return
    app_state["current_analysis_result"] = result
    app_state["current_analysis_results"] = export_result
    app_state["current_analysis_context"] = context
    app_state["current_analysis_run_id"] = run_id
    app_state["current_analysis_saved"] = bool(saved)
    app_state["current_analysis_saved_meta"] = dict(saved_meta) if saved_meta is not None else None
    app_state["current_analysis_saved_dir"] = saved_dir
    app_state["current_analysis_report_path"] = report_path
    app_state["results_ready"] = result is not None


__all__ = [
    "invalidate_analysis",
    "invalidate_clustering",
    "invalidate_preparation",
    "set_active_analysis_result",
    "set_active_mask",
]
