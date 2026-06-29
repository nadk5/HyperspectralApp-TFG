"""Analysis-stage controller callbacks."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import pandas as pd

from analysis.runners import run_selected_analyses
from storage.project_paths import get_new_york_timestamp


class AnalysisController:
    """Own analysis execution over the current prepared workflow state."""

    def __init__(
        self,
        *,
        state,
        analysis_button,
        button_loading: Callable[[Any, str], AbstractContextManager],
        analysis_checks: dict[str, Any],
        spike_threshold,
        set_status: Callable[[str], None],
        get_active_cube: Callable[[], Any],
        get_active_mask: Callable[[], Any],
        active_mask_has_pixels: Callable[[], bool],
        build_current_area_definition: Callable[[], Any],
        get_analysis_storage_name: Callable[[], str | None],
        uses_whole_image: Callable[[], bool],
        has_cluster_state: Callable[[], bool],
        get_analysis_cluster_ids: Callable[[Any | None], list[int]],
        get_visible_cluster_ids: Callable[[Any | None], list[int]],
        get_cluster_display_name: Callable[[int, Any | None], str],
        get_cluster_color: Callable[[int, Any | None], str | None],
        show_analysis_message: Callable[[str, bool], None],
        update_summary: Callable[[], None],
        open_results_view: Callable[[], None],
        refresh_visible_ui: Callable[[], None],
        set_active_analysis_result: Callable[..., None],
        summarize_spikes: Callable[[Any], Any],
    ) -> None:
        self.state = state
        self.analysis_button = analysis_button
        self.button_loading = button_loading
        self.analysis_checks = analysis_checks
        self.spike_threshold = spike_threshold
        self.set_status = set_status
        self.get_active_cube = get_active_cube
        self.get_active_mask = get_active_mask
        self.active_mask_has_pixels = active_mask_has_pixels
        self.build_current_area_definition = build_current_area_definition
        self.get_analysis_storage_name = get_analysis_storage_name
        self.uses_whole_image = uses_whole_image
        self.has_cluster_state = has_cluster_state
        self.get_analysis_cluster_ids = get_analysis_cluster_ids
        self.get_visible_cluster_ids = get_visible_cluster_ids
        self.get_cluster_display_name = get_cluster_display_name
        self.get_cluster_color = get_cluster_color
        self.show_analysis_message = show_analysis_message
        self.update_summary = update_summary
        self.open_results_view = open_results_view
        self.refresh_visible_ui = refresh_visible_ui
        self.set_active_analysis_result = set_active_analysis_result
        self.summarize_spikes = summarize_spikes

    def run_selected_analyses(self, _=None) -> None:
        with self.button_loading(self.analysis_button, "Running analysis...") as active:
            if not active:
                return
            cube = self.get_active_cube()
            mask = self.get_active_mask()
            waves = self.state["waves"]
            if cube is None or waves is None or mask is None:
                message = "Load a dataset before running analyses."
                self.show_analysis_message(message, True)
                self.set_status(message)
                return
            if not self.active_mask_has_pixels():
                message = (
                    "The current analysis area is empty. Create or edit the mask so it contains at least one pixel before running analyses."
                )
                self.show_analysis_message(message, True)
                self.set_status(message)
                return
            selected = [key for key, checkbox in self.analysis_checks.items() if checkbox.value]
            if not selected:
                message = "Select at least one analysis to run."
                self.show_analysis_message(message, True)
                self.set_status(message)
                return
            try:
                region_definition = self.build_current_area_definition()
                run_id = get_new_york_timestamp()
                analysis_result = run_selected_analyses(
                    cube=cube,
                    wavelengths=waves,
                    analysis_mask=mask,
                    region_definition=region_definition,
                    analysis_config={
                        "selected_analyses": selected,
                        "spectra_source": self.state["spectra_mode"],
                        "spectrum_display_mode": self.state["spectrum_display_mode"],
                    },
                    false_rgb=self.state["false_rgb"],
                    included_band_mask=self.state.get("included_wavelength_mask"),
                    wavelength_exclusion_metadata=self.state.get("excluded_wavelength_metadata"),
                )
            except Exception as e:
                message = f"Analysis failed: {type(e).__name__}: {e}"
                self.show_analysis_message(message, True)
                self.set_status(message)
                return

            try:
                spike_outlier_df = self.state.get("spike_outlier_df")
                analysis_result["spike_info"] = {
                    "included": spike_outlier_df is not None,
                    "summary": self.summarize_spikes(spike_outlier_df) if spike_outlier_df is not None else None,
                    "parameters": {
                        "threshold": float(self.spike_threshold.value),
                        "max_degree": 5,
                        "half_window": 5,
                    } if spike_outlier_df is not None else None,
                    "detailed_metadata_available": spike_outlier_df is not None,
                }
                area_metadata = dict((region_definition or {}).get("metadata") or {})
                area_mode = analysis_result["metadata"]["area_mode"]
                selected_cluster_ids = (
                    self.get_analysis_cluster_ids()
                    if area_mode == "selected_clusters"
                    else (self.get_visible_cluster_ids() if self.has_cluster_state() else [])
                )
                analysis_input = {
                    "region_mode": area_mode,
                    "region_mode_label": (
                        "Selected clustering regions"
                        if area_mode == "selected_clusters"
                        else ("Whole analysis area" if area_mode == "whole" else "Automatic subdivision")
                    ),
                    "source_type": area_metadata.get("input_source_type") or area_metadata.get("source_type"),
                    "region_source_type": area_metadata.get("region_source_type") or area_metadata.get("source_type"),
                    "source_scope": area_metadata.get("source_scope"),
                    "source_name": area_metadata.get("source_name"),
                    "source_artifact_id": area_metadata.get("source_artifact_id"),
                    "dependency_snapshot_id": "cluster_region_dependency" if area_mode == "selected_clusters" else None,
                    "selected_cluster_ids": list(area_metadata.get("selected_cluster_ids") or selected_cluster_ids or []),
                    "selected_cluster_names": list(area_metadata.get("selected_cluster_names") or [
                        self.get_cluster_display_name(cid, None) for cid in selected_cluster_ids
                    ]),
                    "selected_cluster_colors": list(area_metadata.get("selected_cluster_colors") or [
                        self.get_cluster_color(cid, None) for cid in selected_cluster_ids
                    ]),
                    "cluster_pixel_counts": dict(area_metadata.get("cluster_pixel_counts") or {}),
                    "source_mask_context": self.state.get("current_mask_name"),
                    "active_mask_context": self.state.get("active_mask_context"),
                    "source_dataset_name": self.state.get("raw_file_path"),
                    "wavelength_exclusion_metadata": self.state.get("excluded_wavelength_metadata"),
                    "created_at": run_id,
                }
                active_mask_context = self.state.get("active_mask_context")
                if active_mask_context:
                    artifacts = analysis_result.setdefault("artifacts", {})
                    artifacts["active_mask_context"] = active_mask_context
                    if self.state.get("active_mask_origin_map") is not None:
                        artifacts["active_mask_origin_map"] = self.state.get("active_mask_origin_map")
                    if self.state.get("active_mask_overlap_mask") is not None:
                        artifacts["active_mask_overlap_mask"] = self.state.get("active_mask_overlap_mask")
                    if self.state.get("cluster_source_summary"):
                        analysis_result.setdefault("tables", {})["cluster_summary_by_source_mask"] = pd.DataFrame(self.state.get("cluster_source_summary"))
                if area_mode == "selected_clusters":
                    cluster_state_snapshot = dict(self.state.get("cluster_state") or {})
                    cluster_state_snapshot.pop("roi_mask", None)
                    cluster_state_snapshot.pop("cluster_leaf_map", None)
                    analysis_result.setdefault("artifacts", {})["cluster_region_dependency"] = {
                        "schema_version": 1,
                        "kind": "cluster_region_dependency",
                        "dependency_snapshot_id": "cluster_region_dependency",
                        "source_type": analysis_input.get("source_type") or "cluster_artifact",
                        "region_source_type": analysis_input.get("region_source_type") or "cluster_region",
                        "source_scope": analysis_input.get("source_scope"),
                        "source_name": analysis_input.get("source_name"),
                        "source_artifact_id": analysis_input.get("source_artifact_id"),
                        "selected_cluster_ids": list(analysis_input["selected_cluster_ids"]),
                        "selected_cluster_names": list(analysis_input["selected_cluster_names"]),
                        "selected_cluster_colors": list(analysis_input["selected_cluster_colors"]),
                        "cluster_pixel_counts": dict(analysis_input["cluster_pixel_counts"]),
                        "created_at": run_id,
                        "source_mask_context": analysis_input.get("source_mask_context"),
                        "active_mask_context": active_mask_context,
                        "source_dataset_name": analysis_input.get("source_dataset_name"),
                        "cluster_state": cluster_state_snapshot,
                        "cluster_label_map": self.state.get("cluster_label_map"),
                        "roi_mask": self.state.get("roi_mask"),
                        "active_mask_origin_map": self.state.get("active_mask_origin_map"),
                        "active_mask_overlap_mask": self.state.get("active_mask_overlap_mask"),
                        "cluster_source_summary": self.state.get("cluster_source_summary"),
                        "cluster_mean_spectra": self.state.get("cluster_mean_spectra"),
                        "cluster_mode_spectra": self.state.get("cluster_mode_spectra"),
                    }
                analysis_context = {
                    "run_id": run_id,
                    "selected_analyses": selected,
                    "mask_name": self.get_analysis_storage_name(),
                    "mask_mode": "whole_image" if self.uses_whole_image() else self.state["active_mask_mode"],
                    "mask_selection_mode": self.state["mask_selection_mode"],
                    "prepared_input": "selected_clusters" if area_mode == "selected_clusters" else ("selected_clusters" if self.has_cluster_state() else "active_mask"),
                    "selected_clusters": list(analysis_input["selected_cluster_ids"]) if analysis_input["selected_cluster_ids"] else None,
                    "analysis_target_mode": self.state["analysis_target_mode"],
                    "spectra_source": self.state["spectra_mode"],
                    "spectrum_display_mode": self.state["spectrum_display_mode"],
                    "area_mode": area_mode,
                    "n_regions": analysis_result["metadata"]["n_regions"],
                    "analysis_input": analysis_input,
                    "active_mask_context": active_mask_context,
                    "source_kind": "current_workflow",
                }
                self.set_active_analysis_result(
                    analysis_result,
                    None,
                    analysis_context,
                    run_id=run_id,
                    saved=False,
                )
                self.update_summary()
                self.open_results_view()
            except Exception as e:
                message = f"Analysis completed but results could not be prepared: {type(e).__name__}: {e}"
                self.show_analysis_message(message, True)
                self.set_status(message)
                return

            message = "Selected analyses completed. Results are now open for review."
            self.show_analysis_message(message, False)
            self.set_status(message)
