"""Mutable runtime state for the notebook application.

This module introduces a dedicated ``AppState`` owner instead of relying on a
plain nested closure dictionary. The object stays intentionally lightweight:
existing code can still treat it like a mapping while new code can use
explicit transition methods.
"""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from copy import deepcopy
from typing import Any


DEFAULT_APP_STATE: dict[str, Any] = {
    "entry_mode": "workflow",
    "workflow_mode": "new",
    "review_item_kind": None,
    "source_mode": "new_raw",
    "raw_file_path": None,
    "cube_data": None,
    "corrected_cube_data": None,
    "corrected_cube_metadata": None,
    "waves": None,
    "excluded_wavelength_ranges": [],
    "included_wavelength_mask": None,
    "excluded_wavelength_metadata": {},
    "false_rgb": None,
    "false_rgb_cache": None,
    "base_mask": None,
    "active_masks": {},
    "active_joint_mask": None,
    "active_mask_origin_map": None,
    "active_mask_overlap_mask": None,
    "active_mask_context": None,
    "cleanup_source_mask_name": None,
    "pending_mask_preview": None,
    "analysis_mask": None,
    "mask_source": "none",
    "full_mask": None,
    "buffered_mask": None,
    "analysis_target_mode": "whole_image",
    "mask_selection_mode": "manual",
    "mask_dirty": False,
    "active_mask_mode": "original",
    "roi_mask": None,
    "cluster_state": None,
    "cluster_label_map": None,
    "cluster_metadata": None,
    "cluster_names": None,
    "cluster_counts_by_id": {},
    "cluster_source_summary": [],
    "pending_cluster_name_edits": {},
    "cluster_overlay_alpha": 0.8,
    "selected_clusters": [],
    "cluster_selection_ids": [],
    "visible_cluster_ids": [],
    "analysis_cluster_ids": [],
    "cluster_mean_spectra": None,
    "cluster_mode_spectra": None,
    "cluster_spectra_cache": None,
    "current_cluster_artifact_id": None,
    "cluster_dirty": False,
    "current_cluster_source_scope": "whole_image",
    "current_cluster_source_name": None,
    "spectral_cleanup_state": None,
    "spectral_cleanup_undo": None,
    "cleanup_source_options_signature": tuple(),
    "cleanup_selected_cluster_regions": None,
    "pending_project_action": None,
    "pending_overwrite_confirmation": None,
    "spectrum_display_mode": "both",
    "spectra_mode": "raw",
    "current_project": None,
    "current_mask_name": None,
    "spike_outlier_df": None,
    "correction_df": None,
    "despike_persistence_metadata": None,
    "despike_saved_state": None,
    "robust_z": None,
    "last_prepare_result": None,
    "last_prepare_view": None,
    "active_selector": None,
    "workspace_fig": None,
    "workspace_renderer": None,
    "workspace_spectral_envelope_cache": None,
    "tool_output_figs": [],
    "tool_output_owner": None,
    "tool_output_signature": None,
    "pending_cluster_selection": [],
    "prepare_started": False,
    "results_ready": False,
    "current_analysis_result": None,
    "current_analysis_results": None,
    "current_analysis_context": None,
    "current_analysis_run_id": None,
    "current_analysis_saved": False,
    "current_analysis_saved_meta": None,
    "current_analysis_saved_dir": None,
    "current_analysis_report_path": None,
    "last_export_dir": None,
    "last_export_file": None,
    "workflow_tab_index": 0,
    "primary_tab": "Data",
    "inspector_open": True,
    "inspector_pinned": False,
    "last_action": "App initialized",
}


class AppState(MutableMapping[str, Any]):
    """Mutable runtime state with mapping semantics."""

    def __init__(self, initial: dict[str, Any] | None = None):
        self._data = deepcopy(DEFAULT_APP_STATE)
        if initial:
            self._data.update(initial)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, name: str) -> Any:
        if name == "_data":
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_data":
            super().__setattr__(name, value)
            return
        if "_data" in self.__dict__ and name in self._data:
            self._data[name] = value
            return
        super().__setattr__(name, value)

    def copy_data(self) -> dict[str, Any]:
        return dict(self._data)

    def set_matplotlib_backend(self, backend: str) -> None:
        self._data["matplotlib_backend"] = backend

    def set_last_action(self, message: str) -> None:
        self._data["last_action"] = message

    def set_workflow_mode(self, mode: str, review_item_kind: str | None = None) -> None:
        self._data["workflow_mode"] = mode
        self._data["review_item_kind"] = review_item_kind

    def sync_analysis_target_mode(self) -> str:
        self._data["analysis_target_mode"] = (
            "whole_image"
            if self._data.get("base_mask") is None and self._data.get("active_joint_mask") is None
            else "mask"
        )
        return self._data["analysis_target_mode"]

    def set_pending_project_action(self, kind: str, origin_tool: str | None, payload: dict[str, Any] | None = None) -> None:
        pending = {
            "kind": kind,
            "origin_tool": origin_tool,
            "payload": dict(payload or {}),
        }
        self._data["pending_project_action"] = pending

    def clear_pending_project_action(self) -> None:
        self._data["pending_project_action"] = None

    def clear_analysis(self) -> None:
        self._data["results_ready"] = False
        self._data["current_analysis_result"] = None
        self._data["current_analysis_results"] = None
        self._data["current_analysis_context"] = None
        self._data["current_analysis_run_id"] = None
        self._data["current_analysis_saved"] = False
        self._data["current_analysis_saved_meta"] = None
        self._data["current_analysis_saved_dir"] = None
        self._data["current_analysis_report_path"] = None
        self._data["last_export_dir"] = None
        self._data["last_export_file"] = None

    def clear_preparation(self, *, retain_corrected_cube: bool = False) -> None:
        if not retain_corrected_cube:
            self._data["corrected_cube_data"] = None
            self._data["corrected_cube_metadata"] = None
            self._data["spike_outlier_df"] = None
            self._data["correction_df"] = None
            self._data["despike_saved_state"] = None
            self._data["robust_z"] = None
        self._data["last_prepare_result"] = None
        self._data["last_prepare_view"] = None
        self._data["prepare_started"] = bool(self._data.get("corrected_cube_data") is not None) if retain_corrected_cube else False
        if not retain_corrected_cube and self._data.get("spectra_mode") == "corrected":
            self._data["spectra_mode"] = "raw"
        self.clear_analysis()

    def set_base_mask(self, mask: Any, *, source: str, name: str | None = None, dirty: bool = False) -> None:
        if source != "active_masks":
            self.clear_active_masks()
        self._data["base_mask"] = mask
        self._data["analysis_mask"] = None if mask is None else mask.copy()
        self._data["full_mask"] = None if mask is None else mask.copy()
        self._data["buffered_mask"] = None
        self._data["spectral_cleanup_state"] = None
        self._data["mask_source"] = source
        self._data["mask_selection_mode"] = "manual"
        self._data["active_mask_mode"] = "original"
        self._data["analysis_target_mode"] = "whole_image" if mask is None else "mask"
        self._data["mask_dirty"] = bool(dirty)
        if name is not None:
            self._data["current_mask_name"] = name

    def clear_base_mask(self) -> None:
        self.clear_active_masks()
        self._data["base_mask"] = None
        self._data["analysis_mask"] = None
        self._data["full_mask"] = None
        self._data["buffered_mask"] = None
        self._data["spectral_cleanup_state"] = None
        self._data["mask_source"] = "none"
        self._data["mask_selection_mode"] = "manual"
        self._data["active_mask_mode"] = "original"
        self._data["mask_dirty"] = False
        self._data["current_mask_name"] = None
        self._data["analysis_target_mode"] = "whole_image"

    def set_active_masks(
        self,
        *,
        active_masks: dict[str, Any],
        joint_mask: Any,
        origin_map: Any,
        overlap_mask: Any,
        context: dict[str, Any],
        display_name: str | None = None,
    ) -> None:
        self._data["active_masks"] = dict(active_masks or {})
        self._data["active_joint_mask"] = joint_mask
        self._data["active_mask_origin_map"] = origin_map
        self._data["active_mask_overlap_mask"] = overlap_mask
        self._data["active_mask_context"] = dict(context or {})
        names = list((context or {}).get("active_mask_names") or self._data["active_masks"].keys())
        self._data["cleanup_source_mask_name"] = names[0] if names else None
        self._data["base_mask"] = joint_mask
        self._data["analysis_mask"] = None if joint_mask is None else joint_mask.copy()
        self._data["full_mask"] = None if joint_mask is None else joint_mask.copy()
        self._data["buffered_mask"] = None
        self._data["spectral_cleanup_state"] = None
        self._data["cleanup_selected_cluster_regions"] = None
        self._data["mask_source"] = "active_masks"
        self._data["mask_selection_mode"] = "manual"
        self._data["active_mask_mode"] = "original"
        self._data["analysis_target_mode"] = "whole_image" if joint_mask is None else "mask"
        self._data["mask_dirty"] = False
        if display_name is not None:
            self._data["current_mask_name"] = display_name

    def clear_active_masks(self) -> None:
        self._data["active_masks"] = {}
        self._data["active_joint_mask"] = None
        self._data["active_mask_origin_map"] = None
        self._data["active_mask_overlap_mask"] = None
        self._data["active_mask_context"] = None
        self._data["cleanup_source_mask_name"] = None

    def apply_cluster_state(
        self,
        *,
        cluster_state: Any,
        roi_mask: Any,
        cluster_label_map: Any,
        cluster_metadata: Any,
        cluster_names: Any,
        cluster_counts_by_id: dict[int, int],
        cluster_selection_ids: list[int],
        visible_cluster_ids: list[int],
        analysis_cluster_ids: list[int],
        selected_clusters: list[int],
        pending_cluster_selection: list[int],
        cluster_mean_spectra: Any,
        cluster_mode_spectra: Any,
        mask_dirty: bool = False,
    ) -> None:
        self._data["cluster_state"] = cluster_state
        self._data["mask_selection_mode"] = "clustered"
        self._data["roi_mask"] = roi_mask
        self._data["cluster_label_map"] = cluster_label_map
        self._data["cluster_metadata"] = cluster_metadata
        self._data["cluster_names"] = cluster_names
        self._data["cluster_counts_by_id"] = dict(cluster_counts_by_id)
        self._data["cluster_source_summary"] = list((cluster_state or {}).get("cluster_source_summary") or [])
        self._data["pending_cluster_name_edits"] = {}
        self._data["cluster_selection_ids"] = list(cluster_selection_ids)
        self._data["visible_cluster_ids"] = list(visible_cluster_ids)
        self._data["analysis_cluster_ids"] = list(analysis_cluster_ids)
        self._data["selected_clusters"] = list(selected_clusters)
        self._data["pending_cluster_selection"] = list(pending_cluster_selection)
        self._data["cluster_mean_spectra"] = cluster_mean_spectra
        self._data["cluster_mode_spectra"] = cluster_mode_spectra
        self._data["spectral_cleanup_state"] = None
        self._data["cleanup_selected_cluster_regions"] = None
        self._data["cluster_dirty"] = bool(mask_dirty)
        self._data["mask_dirty"] = False

    def clear_cluster_state(self, *, reset_mode: bool = False) -> None:
        self._data["cluster_state"] = None
        self._data["roi_mask"] = None
        self._data["cluster_label_map"] = None
        self._data["cluster_metadata"] = None
        self._data["cluster_names"] = None
        self._data["cluster_counts_by_id"] = {}
        self._data["cluster_source_summary"] = []
        self._data["pending_cluster_name_edits"] = {}
        self._data["selected_clusters"] = []
        self._data["cluster_selection_ids"] = []
        self._data["visible_cluster_ids"] = []
        self._data["analysis_cluster_ids"] = []
        self._data["cluster_mean_spectra"] = None
        self._data["cluster_mode_spectra"] = None
        self._data["cluster_spectra_cache"] = None
        self._data["current_cluster_artifact_id"] = None
        self._data["cluster_dirty"] = False
        self._data["spectral_cleanup_state"] = None
        self._data["spectral_cleanup_undo"] = None
        self._data["cleanup_selected_cluster_regions"] = None
        if self._data.get("base_mask") is not None:
            self._data["analysis_mask"] = self._data["base_mask"].copy()
            self._data["full_mask"] = self._data["base_mask"].copy()
        if reset_mode:
            self._data["mask_selection_mode"] = "manual"

    def clear_workflow_objects_for_review(self) -> None:
        """Clear editable workflow objects before loading a read-only saved result."""

        self._data["raw_file_path"] = None
        self._data["cube_data"] = None
        self._data["waves"] = None
        self._data["false_rgb"] = None
        self._data["false_rgb_cache"] = None
        self.clear_base_mask()
        self.clear_preparation()
        self.clear_cluster_state(reset_mode=False)

    def clear_tool_view_state(self) -> None:
        """Clear transient rendered tool state without touching durable workflow data."""

        self._data["tool_output_figs"] = []
        self._data["tool_output_owner"] = None
        self._data["tool_output_signature"] = None
        self._data["workspace_fig"] = None
        self._data["workspace_renderer"] = None
        self._data["workspace_spectral_envelope_cache"] = None
        self._data["active_selector"] = None

    def set_workflow_position(
        self,
        *,
        tab_index: int,
        primary_tab: str,
        inspector_open: bool | None = None,
        entry_mode: str | None = None,
    ) -> None:
        self._data["workflow_tab_index"] = int(tab_index)
        self._data["primary_tab"] = primary_tab
        if inspector_open is not None:
            self._data["inspector_open"] = bool(inspector_open)
        if entry_mode is not None:
            self._data["entry_mode"] = entry_mode

    def enter_workflow_entry(self) -> None:
        self._data["entry_mode"] = "workflow"

    def open_workflow_step(self, tab_index: int, labels: list[str] | tuple[str, ...], *, inspector_open: bool = True) -> int:
        bounded_index = max(0, min(int(tab_index), len(labels) - 1))
        self.set_workflow_position(
            tab_index=bounded_index,
            primary_tab=str(labels[bounded_index]),
            inspector_open=inspector_open,
            entry_mode="workflow",
        )
        return bounded_index

    def open_results_step(self) -> None:
        self.set_workflow_position(
            tab_index=6,
            primary_tab="Results",
            inspector_open=True,
            entry_mode="workflow",
        )

    def clamp_workflow_step(self, max_step: int, labels: list[str] | tuple[str, ...] | None = None) -> int:
        bounded_index = max(0, min(int(self._data.get("workflow_tab_index", 0)), int(max_step)))
        self._data["workflow_tab_index"] = bounded_index
        if labels is not None and 0 <= bounded_index < len(labels):
            self._data["primary_tab"] = str(labels[bounded_index])
        return bounded_index

    def select_primary_tab(self, tab_label: str) -> None:
        self._data["primary_tab"] = tab_label

    def hide_inspector_unless_pinned(self) -> bool:
        if not self._data.get("inspector_pinned"):
            self._data["inspector_open"] = False
            return True
        return False

    def toggle_inspector(self) -> bool:
        self._data["inspector_open"] = not bool(self._data.get("inspector_open"))
        return self._data["inspector_open"]

    def toggle_inspector_pin(self) -> bool:
        self._data["inspector_pinned"] = not bool(self._data.get("inspector_pinned"))
        if self._data["inspector_pinned"]:
            self._data["inspector_open"] = True
        return self._data["inspector_pinned"]

    def close_inspector(self) -> None:
        self._data["inspector_open"] = False
        self._data["inspector_pinned"] = False

    def set_active_analysis_result(
        self,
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
        self._data["current_analysis_result"] = result
        self._data["current_analysis_results"] = export_result
        self._data["current_analysis_context"] = context
        self._data["current_analysis_run_id"] = run_id
        self._data["current_analysis_saved"] = bool(saved)
        # Keep one compact metadata record so the UI can tell when the current run is already persisted.
        self._data["current_analysis_saved_meta"] = dict(saved_meta) if saved_meta is not None else None
        self._data["current_analysis_saved_dir"] = saved_dir
        self._data["current_analysis_report_path"] = report_path
        self._data["results_ready"] = result is not None

    def enter_review_mode(self, review_item_kind: str = "analysis_run") -> None:
        self._data["workflow_mode"] = "review_analysis"
        self._data["review_item_kind"] = review_item_kind

    def set_saved_analysis_review(
        self,
        *,
        project_name: str,
        analysis_result: Any,
        context: Any,
        run_id: str | None,
        saved_meta: dict[str, Any],
        saved_dir: str | None,
        report_path: str | None,
        spike_outlier_df: Any = None,
        correction_df: Any = None,
        false_rgb: Any = None,
    ) -> None:
        """Install a saved analysis bundle as the current read-only review state."""

        self.set_active_analysis_result(
            analysis_result,
            analysis_result,
            context,
            run_id=run_id,
            saved=True,
            saved_meta=saved_meta,
            saved_dir=saved_dir,
            report_path=report_path,
        )
        self._data["current_project"] = project_name
        self._data["spike_outlier_df"] = spike_outlier_df
        self._data["correction_df"] = correction_df
        if false_rgb is not None:
            self._data["false_rgb"] = false_rgb
        self.enter_review_mode("analysis_run")
        self.set_workflow_position(
            tab_index=6,
            primary_tab="Results",
            inspector_open=True,
            entry_mode="workflow",
        )
