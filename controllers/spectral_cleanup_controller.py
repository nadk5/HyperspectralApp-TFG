"""Spectral-cleanup controller callbacks."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import numpy as np

import app.cleanup_workflow as app_cleanup_workflow
from app.save_rules import get_cleanup_cluster_artifact_save_status, get_cleanup_mask_save_status
from analysis.spectral_cleanup import (
    apply_cleanup_step,
    build_cleaned_cluster_state,
    build_cleanup_step_preview,
    compute_cluster_cleanup_spectra,
    current_cleanup_mask,
    initialize_cleanup_state_for_clusters,
    initialize_cleanup_state_for_mask,
    recompute_cleanup_state,
    reset_cleanup_state,
)
from masks.active import load_project_mask
from storage.cluster_store import save_cluster_artifact_to_project
from storage.mask_store import save_mask_to_project
from storage.project_paths import get_new_york_timestamp
from ui.widgets.cleanup_viewer import build_cleanup_deviation_viewer
from preprocess.wavelength_exclusions import apply_included_wavelength_mask


class SpectralCleanupController:
    """Own iterative spectral-cleanup state, preview, apply, reset, and save flows."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        apply_step_button,
        undo_button,
        reset_button,
        button_loading: Callable[[Any, str], AbstractContextManager],
        set_status: Callable[[str], None],
        get_active_cube: Callable[[], Any],
        get_active_mask: Callable[[], Any],
        uses_whole_image: Callable[[], bool],
        has_cluster_state: Callable[[], bool],
        get_cluster_state: Callable[[], Any],
        get_analysis_cluster_ids: Callable[[Any | None], list[int]],
        get_active_cluster_ids: Callable[[Any | None], list[int]],
        get_cluster_display_name: Callable[[int, Any | None], str],
        get_cluster_color: Callable[[int, Any | None], str | None],
        get_current_cluster_scope: Callable[[], dict[str, Any] | None],
        get_cleanup_source_signature: Callable[[], Any],
        display_tool_figures: Callable[[str, list[Any], str | None, Any | None], None],
        refresh_visible_ui: Callable[[], None],
        render_entry_content: Callable[[], None],
        update_summary: Callable[[], None],
        redraw_current_view: Callable[[str], None],
        set_base_mask: Callable[..., Any],
        clear_prepare_cache: Callable[..., None],
        compute_buffered_mask: Callable[[], None],
        sync_analysis_target_mode: Callable[[], str],
        queue_project_recovery: Callable[..., None],
        refresh_masks: Callable[[], None],
        refresh_cluster_artifacts: Callable[[], None],
        sync_saved_artifact_selection: Callable[..., None],
        clear_pending_project_action: Callable[[], None],
        clear_cluster_state: Callable[..., None],
        set_active_masks_from_names: Callable[[list[str]], dict[str, Any]],
        refresh_active_mask_widgets: Callable[[], None],
        cleanup_mode_toggle,
        cleanup_source_mask_dd,
        cleanup_cluster_select,
        cleanup_select_all_clusters_btn,
        cleanup_deselect_all_clusters_btn,
        cleanup_threshold_mode_toggle,
        cleanup_remove_percent_slider,
        cleanup_absolute_threshold_text,
        cleanup_mask_name_text,
        cleanup_update_mask_button=None,
        cleanup_cluster_artifact_name_text,
        cleanup_update_cluster_artifact_button=None,
        cleanup_project_name_text,
        mask_selection_mode_toggle,
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.apply_step_button = apply_step_button
        self.undo_button = undo_button
        self.reset_button = reset_button
        self.button_loading = button_loading
        self.set_status = set_status
        self.get_active_cube = get_active_cube
        self.get_active_mask = get_active_mask
        self.uses_whole_image = uses_whole_image
        self.has_cluster_state = has_cluster_state
        self.get_cluster_state = get_cluster_state
        self.get_analysis_cluster_ids = get_analysis_cluster_ids
        self.get_active_cluster_ids = get_active_cluster_ids
        self.get_cluster_display_name = get_cluster_display_name
        self.get_cluster_color = get_cluster_color
        self.get_current_cluster_scope = get_current_cluster_scope
        self.get_cleanup_source_signature = get_cleanup_source_signature
        self.display_tool_figures = display_tool_figures
        self.refresh_visible_ui = refresh_visible_ui
        self.render_entry_content = render_entry_content
        self.update_summary = update_summary
        self.redraw_current_view = redraw_current_view
        self.set_base_mask = set_base_mask
        self.clear_prepare_cache = clear_prepare_cache
        self.compute_buffered_mask = compute_buffered_mask
        self.sync_analysis_target_mode = sync_analysis_target_mode
        self.queue_project_recovery = queue_project_recovery
        self.refresh_masks = refresh_masks
        self.refresh_cluster_artifacts = refresh_cluster_artifacts
        self.sync_saved_artifact_selection = sync_saved_artifact_selection
        self.clear_pending_project_action = clear_pending_project_action
        self.clear_cluster_state = clear_cluster_state
        self.set_active_masks_from_names = set_active_masks_from_names
        self.refresh_active_mask_widgets = refresh_active_mask_widgets
        self.cleanup_mode_toggle = cleanup_mode_toggle
        self.cleanup_source_mask_dd = cleanup_source_mask_dd
        self.cleanup_cluster_select = cleanup_cluster_select
        self.cleanup_select_all_clusters_btn = cleanup_select_all_clusters_btn
        self.cleanup_deselect_all_clusters_btn = cleanup_deselect_all_clusters_btn
        self.cleanup_threshold_mode_toggle = cleanup_threshold_mode_toggle
        self.cleanup_remove_percent_slider = cleanup_remove_percent_slider
        self.cleanup_absolute_threshold_text = cleanup_absolute_threshold_text
        self.cleanup_mask_name_text = cleanup_mask_name_text
        self.cleanup_update_mask_button = cleanup_update_mask_button
        self.cleanup_cluster_artifact_name_text = cleanup_cluster_artifact_name_text
        self.cleanup_update_cluster_artifact_button = cleanup_update_cluster_artifact_button
        self.cleanup_project_name_text = cleanup_project_name_text
        self.mask_selection_mode_toggle = mask_selection_mode_toggle
        self._syncing_cluster_selector = False

    def _computational_cube(self):
        return apply_included_wavelength_mask(
            self.get_active_cube(),
            self.state.get("included_wavelength_mask"),
        )

    def apply_source_mask(self, change=None) -> None:
        if change is not None and change.get("name") != "value":
            return
        value = self.cleanup_source_mask_dd.value
        app_cleanup_workflow.clear_cleanup_working_state(self.state, cleanup_source_name=value)
        self._update_undo_button()
        self.refresh_visible_ui()

    def apply_input_mode(self, change=None) -> None:
        if change is not None and change.get("name") != "value":
            return
        if self.cleanup_mode_toggle.value == "clusters":
            self.sync_cluster_region_selector()
        app_cleanup_workflow.clear_cleanup_working_state(self.state)
        self._update_undo_button()
        self.render_entry_content()

    def _cluster_region_options(self) -> list[dict[str, Any]]:
        if not self.has_cluster_state():
            return []
        cluster_state = self.get_cluster_state()
        return app_cleanup_workflow.build_cleanup_cluster_region_options(
            self.state,
            cluster_state=cluster_state,
            active_cluster_ids=self.get_active_cluster_ids(cluster_state),
            cluster_name_provider=self.get_cluster_display_name,
        )

    def sync_cluster_region_selector(self) -> None:
        if self.cleanup_cluster_select is None:
            return
        options = self._cluster_region_options()
        selected = app_cleanup_workflow.sync_cleanup_cluster_region_selection(self.state, options)
        widget_options = [(str(item["label"]), str(item["value"])) for item in options]
        self._syncing_cluster_selector = True
        try:
            if tuple(self.cleanup_cluster_select.options) != tuple(widget_options):
                self.cleanup_cluster_select.options = widget_options
            valid = {str(value) for _, value in widget_options}
            current = tuple(str(value) for value in (self.cleanup_cluster_select.value or ()) if str(value) in valid)
            desired = tuple(str(value) for value in selected if str(value) in valid)
            if current != desired:
                self.cleanup_cluster_select.value = desired
        finally:
            self._syncing_cluster_selector = False

    def apply_cluster_region_selection(self, change=None) -> None:
        if change is not None and change.get("name") != "value":
            return
        if self._syncing_cluster_selector:
            return
        values = [str(value) for value in (self.cleanup_cluster_select.value or ())]
        self.state["cleanup_selected_cluster_regions"] = values
        app_cleanup_workflow.clear_cleanup_working_state(self.state)
        self._update_undo_button()
        self.refresh_visible_ui()

    def select_all_cluster_regions(self, _=None) -> None:
        self.sync_cluster_region_selector()
        values = tuple(str(value) for _, value in (self.cleanup_cluster_select.options or ()))
        self.cleanup_cluster_select.value = values
        self.apply_cluster_region_selection()

    def deselect_all_cluster_regions(self, _=None) -> None:
        self.cleanup_cluster_select.value = tuple()
        self.apply_cluster_region_selection()

    def handle_threshold_change(self, change=None) -> None:
        if change is not None and change.get("name") != "value":
            return
        self.render_entry_content()

    def _current_threshold_mode(self) -> str:
        return str(self.cleanup_threshold_mode_toggle.value)

    def _current_threshold_value(self) -> float:
        if self._current_threshold_mode() == "absolute":
            return float(self.cleanup_absolute_threshold_text.value)
        return float(self.cleanup_remove_percent_slider.value)

    def _current_state(self) -> dict[str, Any] | None:
        return self.state.get("spectral_cleanup_state")

    def _update_undo_button(self) -> None:
        if self.undo_button is not None:
            self.undo_button.disabled = self.state.get("spectral_cleanup_undo") is None

    def _clear_undo(self) -> None:
        app_cleanup_workflow.clear_undo_state(self.state)
        self._update_undo_button()

    def _preview_signature(self, cleanup_state) -> tuple[Any, str, float, int]:
        return (
            cleanup_state.get("signature"),
            self._current_threshold_mode(),
            float(self._current_threshold_value()),
            int(cleanup_state.get("iteration_count", 0)),
        )

    def _ensure_state(self, *, reinitialize=False):
        source_signature = self.get_cleanup_source_signature()
        cleanup_state = None if reinitialize else self._current_state()
        if cleanup_state and cleanup_state.get("signature") == source_signature and cleanup_state.get("input_mode") == self.cleanup_mode_toggle.value:
            return cleanup_state

        cube = self._computational_cube()
        if cube is None or self.state.get("waves") is None:
            raise ValueError("Load a dataset first.")
        if self.cleanup_mode_toggle.value == "clusters":
            if not self.has_cluster_state():
                raise ValueError("No active cluster artifact is available for cleanup.")
            cluster_state = self.get_cluster_state()
            self.sync_cluster_region_selector()
            selected_regions = app_cleanup_workflow.build_selected_cleanup_cluster_regions(
                self.state,
                cluster_state=cluster_state,
                active_cluster_ids=self.get_active_cluster_ids(cluster_state),
                cluster_name_provider=self.get_cluster_display_name,
            )
            if not selected_regions:
                raise ValueError("No cleanup clusters are selected.")
            selected_ids = sorted({int(item["cluster_id"]) for item in selected_regions})
            cluster_info = {
                int(cluster_id): {
                    "name": self.get_cluster_display_name(cluster_id, cluster_state),
                    "color": self.get_cluster_color(cluster_id, cluster_state),
                }
                for cluster_id in self.get_active_cluster_ids(cluster_state)
            }
            cleanup_state = initialize_cleanup_state_for_clusters(
                cube,
                self.state.get("cluster_label_map"),
                selected_ids,
                dataset_signature=source_signature,
                source_label=self.state.get("current_cluster_artifact_id") or "Unsaved in-memory artifact",
                cluster_info=cluster_info,
                active_cluster_ids=self.get_active_cluster_ids(cluster_state),
                roi_mask=self.state.get("roi_mask"),
                selected_cluster_regions=selected_regions,
                origin_map=self.state.get("active_mask_origin_map"),
            )
            if self.cleanup_cluster_artifact_name_text.value.strip() == "":
                self.cleanup_cluster_artifact_name_text.value = self._suggest_cluster_artifact_name()
        else:
            active_masks = dict(self.state.get("active_masks") or {})
            selected_source_name = self.cleanup_source_mask_dd.value if self.cleanup_source_mask_dd is not None else None
            if not active_masks:
                raise ValueError("Activate or save/select a mask before using spectral cleanup.")
            active_names = list(active_masks.keys())
            if len(active_names) == 1:
                selected_source_name = active_names[0]
            if selected_source_name not in active_masks:
                selected_source_name = active_names[0]
                if self.cleanup_source_mask_dd is not None:
                    self.cleanup_source_mask_dd.value = selected_source_name
            app_cleanup_workflow.set_cleanup_source_name(self.state, selected_source_name)
            working_mask = active_masks[selected_source_name].get("mask_array")
            source_label = selected_source_name
            if working_mask is None or not np.asarray(working_mask).astype(bool).any():
                raise ValueError("No active mask or whole-image region is available for cleanup.")
            cleanup_state = initialize_cleanup_state_for_mask(
                cube,
                working_mask,
                dataset_signature=source_signature,
                source_label=source_label,
            )
            if active_masks:
                cleanup_state["source_mask_name"] = selected_source_name
        if self.cleanup_mask_name_text.value.strip() == "":
            self.cleanup_mask_name_text.value = self._suggest_mask_name(cleanup_state)
        app_cleanup_workflow.set_cleanup_state(self.state, cleanup_state)
        self._update_undo_button()
        return cleanup_state

    def _ensure_preview(self):
        cleanup_state = self._ensure_state()
        preview = cleanup_state.get("last_preview")
        if not preview or preview.get("preview_signature") != self._preview_signature(cleanup_state):
            cleanup_state = recompute_cleanup_state(cleanup_state, self._computational_cube())
            cleanup_state = build_cleanup_step_preview(
                cleanup_state,
                threshold_mode=self._current_threshold_mode(),
                threshold_value=self._current_threshold_value(),
            )
            cleanup_state["last_preview"]["preview_signature"] = self._preview_signature(cleanup_state)
            app_cleanup_workflow.set_cleanup_state(self.state, cleanup_state)
            preview = cleanup_state.get("last_preview")
        return cleanup_state, preview

    def _suggest_mask_name(self, cleanup_state=None) -> str:
        cleanup_state = cleanup_state or self._current_state() or {}
        if cleanup_state.get("source_mask_name"):
            return f"{cleanup_state['source_mask_name']}_cleaned"
        current_mask_name = self.state.get("current_mask_name")
        if current_mask_name:
            return f"{current_mask_name}_cleaned"
        if cleanup_state.get("input_mode") == "clusters":
            return "selected_clusters_cleaned"
        return "whole_image_cleaned"

    def _suggest_cluster_artifact_name(self) -> str:
        artifact_id = self.state.get("current_cluster_artifact_id")
        if artifact_id:
            return f"{artifact_id}_cleaned"
        return "cluster_cleaned"

    def _render_state_viewer(self, cleanup_state):
        preview = cleanup_state.get("last_preview") or {}
        region_labels = None
        if cleanup_state.get("input_mode") == "clusters":
            region_labels = {
                int(cluster_id): info.get("name")
                for cluster_id, info in (cleanup_state.get("cluster_info") or {}).items()
            }
        viewer = build_cleanup_deviation_viewer(
            cleanup_state,
            preview=preview,
            region_labels=region_labels,
        )
        self.display_tool_figures(
            "Spectral Cleanup deviation map",
            [viewer],
            owner="spectral_cleanup",
            signature=("spectral_cleanup", cleanup_state.get("signature"), int(cleanup_state.get("iteration_count", 0))),
        )

    def _refresh_preview(self, *, render_ui=True, set_success_status=True) -> bool:
        try:
            cleanup_state = self._ensure_state()
            cleanup_state = recompute_cleanup_state(cleanup_state, self._computational_cube())
            cleanup_state = build_cleanup_step_preview(
                cleanup_state,
                threshold_mode=self._current_threshold_mode(),
                threshold_value=self._current_threshold_value(),
            )
            cleanup_state["last_preview"]["preview_signature"] = self._preview_signature(cleanup_state)
            app_cleanup_workflow.set_cleanup_state(self.state, cleanup_state)
            self._render_state_viewer(cleanup_state)
            if render_ui:
                self.refresh_visible_ui()
            if set_success_status:
                preview = cleanup_state["last_preview"]
                self.set_status(
                    f"Spectral cleanup view refreshed for iteration {int(cleanup_state.get('iteration_count', 0))}. "
                    f"Pixels matching this cleanup step: {int(preview.get('step_removed_pixels', 0))}."
                )
            self._update_undo_button()
            return True
        except Exception as e:
            self.set_status(f"Spectral cleanup refresh failed: {type(e).__name__}: {e}")
            self._update_undo_button()
            return False

    def auto_refresh_preview(self) -> None:
        cleanup_state = self._current_state()
        try:
            if (
                cleanup_state
                and cleanup_state.get("signature") == self.get_cleanup_source_signature()
                and cleanup_state.get("input_mode") == self.cleanup_mode_toggle.value
                and (cleanup_state.get("last_preview") or {}).get("preview_signature") == self._preview_signature(cleanup_state)
            ):
                self._render_state_viewer(cleanup_state)
                self._update_undo_button()
                return
        except Exception:
            pass
        self._refresh_preview(render_ui=False, set_success_status=False)

    def _store_undo_state(self, cleanup_state) -> None:
        app_cleanup_workflow.store_undo_state(
            self.state,
            cleanup_state,
            threshold_mode=self._current_threshold_mode(),
            threshold_value=float(self._current_threshold_value()),
            timestamp=get_new_york_timestamp(),
        )
        self._update_undo_button()

    def undo_last_cleanup(self, _=None) -> None:
        with self.button_loading(self.undo_button, "Undoing...") as active:
            if not active:
                return
            try:
                undo_state = self.state.get("spectral_cleanup_undo")
                if not undo_state:
                    self.set_status("There is no spectral cleanup step to undo.")
                    self._update_undo_button()
                    return
                previous_state = deepcopy(undo_state.get("previous_state") or {})
                if not previous_state:
                    self._clear_undo()
                    self.set_status("Undo state is no longer available.")
                    return
                if previous_state.get("signature") != self.get_cleanup_source_signature():
                    self._clear_undo()
                    self.set_status("Undo is no longer available because the cleanup source changed.")
                    return
                previous_settings = dict(undo_state.get("previous_settings") or {})
                threshold_mode = previous_settings.get("threshold_mode")
                if threshold_mode in {"absolute", "percentile"} and self.cleanup_threshold_mode_toggle.value != threshold_mode:
                    self.cleanup_threshold_mode_toggle.value = threshold_mode
                threshold_value = previous_settings.get("threshold_value")
                if threshold_value is not None:
                    if self._current_threshold_mode() == "absolute":
                        self.cleanup_absolute_threshold_text.value = float(threshold_value)
                    else:
                        self.cleanup_remove_percent_slider.value = int(round(float(threshold_value)))
                cleanup_state = build_cleanup_step_preview(
                    previous_state,
                    threshold_mode=self._current_threshold_mode(),
                    threshold_value=self._current_threshold_value(),
                )
                cleanup_state["last_preview"]["preview_signature"] = self._preview_signature(cleanup_state)
                app_cleanup_workflow.set_cleanup_state(self.state, cleanup_state)
                self._render_state_viewer(cleanup_state)
                self._clear_undo()
                self.update_summary()
                self.refresh_visible_ui()
                self.set_status(
                    f"Undid the last spectral cleanup step. Current working pixels: {int(cleanup_state.get('current_pixel_count', 0))}."
                )
            except Exception as e:
                self.set_status(f"Undo spectral cleanup failed: {type(e).__name__}: {e}")

    def apply_cleanup_step(self, _=None) -> None:
        with self.button_loading(self.apply_step_button, "Applying...") as active:
            if not active:
                return
            try:
                cleanup_state, preview = self._ensure_preview()
                if int(preview.get("step_removed_pixels", 0)) <= 0:
                    self.set_status("This threshold removes no pixels from the current working state.")
                    return
                self._store_undo_state(cleanup_state)
                cleanup_state = apply_cleanup_step(cleanup_state, self._computational_cube())
                cleanup_state = build_cleanup_step_preview(
                    cleanup_state,
                    threshold_mode=self._current_threshold_mode(),
                    threshold_value=self._current_threshold_value(),
                )
                cleanup_state["last_preview"]["preview_signature"] = self._preview_signature(cleanup_state)
                app_cleanup_workflow.set_cleanup_state(self.state, cleanup_state)
                self._render_state_viewer(cleanup_state)
                self.update_summary()
                self.refresh_visible_ui()
                self.set_status(
                    f"Applied cleanup {int(cleanup_state.get('iteration_count', 0))}. "
                    f"Current working pixels: {int(cleanup_state.get('current_pixel_count', 0))}."
                )
            except Exception as e:
                self.set_status(f"Apply cleanup step failed: {type(e).__name__}: {e}")

    def reset_to_original_input(self, _=None) -> None:
        with self.button_loading(self.reset_button, "Resetting...") as active:
            if not active:
                return
            try:
                cleanup_state = self._ensure_state(reinitialize=False)
                if cleanup_state is None:
                    self.set_status("No cleanup working state exists yet.")
                    return
                cleanup_state = reset_cleanup_state(cleanup_state, self._computational_cube())
                cleanup_state = build_cleanup_step_preview(
                    cleanup_state,
                    threshold_mode=self._current_threshold_mode(),
                    threshold_value=self._current_threshold_value(),
                )
                cleanup_state["last_preview"]["preview_signature"] = self._preview_signature(cleanup_state)
                app_cleanup_workflow.set_cleanup_state(self.state, cleanup_state)
                self._clear_undo()
                self._render_state_viewer(cleanup_state)
                self.update_summary()
                self.refresh_visible_ui()
                self.set_status("Spectral cleanup reset to the original input.")
            except Exception as e:
                self.set_status(f"Reset cleanup failed: {type(e).__name__}: {e}")

    def _require_output_mask_name(self, cleanup_state, *, overwrite=False) -> str:
        if overwrite:
            source_name = cleanup_state.get("source_mask_name") or self.state.get("current_mask_name")
            if not source_name:
                raise ValueError("No current mask is available to update.")
            return str(source_name)
        mask_name = self.cleanup_mask_name_text.value.strip()
        if mask_name == "":
            suggested = self._suggest_mask_name(cleanup_state)
            self.cleanup_mask_name_text.value = suggested
            raise ValueError("Enter a new mask name before saving or applying the corrected mask.")
        return mask_name

    def _source_mask_descriptor(self, cleanup_state) -> dict[str, Any]:
        source_name = cleanup_state.get("source_mask_name") or self.state.get("current_mask_name")
        active_masks = dict(self.state.get("active_masks") or {})
        if source_name in active_masks:
            return dict(active_masks[source_name])
        if source_name and self.state.get("current_project"):
            try:
                return load_project_mask(self.project_root, self.state["current_project"], source_name)
            except Exception:
                pass
        return {"name": source_name, "path": None, "metadata": {}}

    def _cleanup_mask_metadata(self, cleanup_state, cleaned_mask, *, apply_mode: str, replaced_mask_name: str | None = None) -> dict[str, Any]:
        source_descriptor = self._source_mask_descriptor(cleanup_state)
        return {
            "source_type": "spectral_cleanup",
            "creation_method": "spectral_cleanup",
            "derived_from_mask_name": source_descriptor.get("name") or cleanup_state.get("source_mask_name") or self.state.get("current_mask_name"),
            "derived_from_mask_path": source_descriptor.get("path"),
            "derived_from_mask_metadata": source_descriptor.get("metadata"),
            "cleanup_method": "iterative_euclidean_distance_from_region_mean",
            "cleanup_parameters": {
                "iteration_count": int(cleanup_state.get("iteration_count", 0)),
                "threshold_mode": self._current_threshold_mode(),
                "threshold_value": float(self._current_threshold_value()),
                "selected_cluster_ids": list(cleanup_state.get("selected_cluster_ids", [])),
            },
            "cleanup_timestamp": get_new_york_timestamp(),
            "source_project": self.state.get("current_project"),
            "raw_image_path": self.state.get("raw_file_path"),
            "source_mode": cleanup_state.get("input_mode"),
            "spectra_source": self.state.get("spectra_mode"),
            "kept_pixel_count": int(cleaned_mask.sum()),
            "removed_pixel_count": int(np.asarray(cleanup_state.get("removed_total_mask")).astype(bool).sum()),
            "immediately_applied_as_current_mask": apply_mode == "apply_current",
            "replaced_active_subset": apply_mode == "replace_subset",
            "replaced_mask_name": replaced_mask_name,
            "active_mask_context_before_apply": self.state.get("active_mask_context"),
        }

    def _save_corrected_mask(self, *, apply_mode: str, overwrite: bool = False) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
        cleanup_state = self._ensure_state()
        cleaned_mask = np.asarray(current_cleanup_mask(cleanup_state)).astype(bool)
        if not cleaned_mask.any():
            raise ValueError("The current cleaned working state is empty, so it cannot be saved as a mask.")
        mask_name = self._require_output_mask_name(cleanup_state, overwrite=overwrite)
        save_status = get_cleanup_mask_save_status(self.state)
        project_name = self.state.get("current_project")
        if save_status.get("required_action") == "save_project":
            pending_kind = {
                "save": "save_spectral_cleanup_mask",
                "apply_current": "save_spectral_cleanup_mask_apply_current",
                "replace_subset": "save_spectral_cleanup_mask_replace_subset",
            }.get(apply_mode, "save_spectral_cleanup_mask")
            self.queue_project_recovery(
                pending_kind,
                "spectral_cleanup",
                project_name_widget=self.cleanup_project_name_text,
                status_message="This cleaned result belongs to an unsaved session. Save the project first, then we'll continue the selected cleanup save action.",
            )
            return None
        replaced_mask_name = cleanup_state.get("source_mask_name") if apply_mode == "replace_subset" else None
        metadata = self._cleanup_mask_metadata(
            cleanup_state,
            cleaned_mask,
            apply_mode=apply_mode,
            replaced_mask_name=replaced_mask_name,
        )
        if overwrite:
            confirm_key = ("mask", project_name, mask_name)
            if self.state.get("pending_overwrite_confirmation") != confirm_key:
                self.state["pending_overwrite_confirmation"] = confirm_key
                self.set_status(f"Will update mask: {mask_name}. Click Update current mask again to confirm.")
                return None
        result = save_mask_to_project(
            project_root=self.project_root,
            project_name=project_name,
            cube_data=self.state["cube_data"],
            waves=self.state["waves"],
            full_mask=cleaned_mask,
            raw_file_path=self.state.get("raw_file_path"),
            mask_name=mask_name,
            mask_metadata=metadata,
            overwrite=overwrite,
        )
        saved_mask_name = result.get("mask_name", mask_name)
        self.cleanup_mask_name_text.value = saved_mask_name
        if overwrite:
            self.state["mask_dirty"] = False
            self.state["pending_overwrite_confirmation"] = None
        self.clear_pending_project_action()
        self.refresh_masks()
        self.refresh_cluster_artifacts()
        self.sync_saved_artifact_selection(project_name=project_name, mask_name=saved_mask_name)
        return result, cleanup_state, cleaned_mask

    def save_current_result_as_mask(self, _=None) -> None:
        try:
            saved = self._save_corrected_mask(apply_mode="save")
            if saved is None:
                return
            result, _cleanup_state, _cleaned_mask = saved
            saved_mask_name = result.get("mask_name", self.cleanup_mask_name_text.value.strip())
            self.update_summary()
            self.refresh_visible_ui()
            self.set_status(f"Saved corrected mask as '{saved_mask_name}'.")
        except Exception as e:
            self.set_status(f"Save cleaned mask failed: {type(e).__name__}: {e}")

    def update_current_mask_from_result(self, _=None) -> None:
        try:
            saved = self._save_corrected_mask(apply_mode="update_current", overwrite=True)
            if saved is None:
                return
            result, _cleanup_state, _cleaned_mask = saved
            saved_mask_name = result.get("mask_name", self.cleanup_mask_name_text.value.strip())
            self.update_summary()
            self.refresh_visible_ui()
            self.set_status(f"Updated current mask '{saved_mask_name}'.")
        except Exception as e:
            self.set_status(f"Update current mask failed: {type(e).__name__}: {e}")

    def save_current_result_and_apply_as_current(self, _=None) -> None:
        try:
            saved = self._save_corrected_mask(apply_mode="apply_current")
            if saved is None:
                return
            result, _cleanup_state, _cleaned_mask = saved
            saved_mask_name = result.get("mask_name", self.cleanup_mask_name_text.value.strip())
            self.clear_cluster_state(reset_mode=False)
            self.set_active_masks_from_names([saved_mask_name])
            app_cleanup_workflow.apply_saved_cleanup_mask_state(self.state)
            self.mask_selection_mode_toggle.value = "manual"
            self.sync_analysis_target_mode()
            self.clear_prepare_cache(retain_corrected_cube=True)
            self.compute_buffered_mask()
            self.refresh_active_mask_widgets()
            self.update_summary()
            self.refresh_visible_ui()
            self.redraw_current_view("Current dataset view")
            self.set_status(f"Saved corrected mask as '{saved_mask_name}' and set it as the current active mask.")
        except Exception as e:
            self.set_status(f"Save and apply cleaned mask failed: {type(e).__name__}: {e}")

    def save_current_result_and_replace_active_subset(self, _=None) -> None:
        try:
            cleanup_state = self._ensure_state()
            old_mask_name = cleanup_state.get("source_mask_name") or self.state.get("cleanup_source_mask_name")
            active_names = list((self.state.get("active_mask_context") or {}).get("active_mask_names") or [])
            if not old_mask_name or old_mask_name not in active_names or len(active_names) <= 1:
                self.set_status("Replacing a subset is only available after cleaning one mask inside a multi-mask active group.")
                return
            saved = self._save_corrected_mask(apply_mode="replace_subset")
            if saved is None:
                return
            result, _cleanup_state, _cleaned_mask = saved
            saved_mask_name = result.get("mask_name", self.cleanup_mask_name_text.value.strip())
            replacement_names = [saved_mask_name if name == old_mask_name else name for name in active_names]
            self.clear_cluster_state(reset_mode=False)
            self.set_active_masks_from_names(replacement_names)
            app_cleanup_workflow.apply_saved_cleanup_mask_state(self.state)
            self.mask_selection_mode_toggle.value = "manual"
            self.sync_analysis_target_mode()
            self.clear_prepare_cache(retain_corrected_cube=True)
            self.compute_buffered_mask()
            self.refresh_active_mask_widgets()
            self.update_summary()
            self.refresh_visible_ui()
            self.redraw_current_view("Active joint mask")
            self.set_status(f"Saved corrected mask as '{saved_mask_name}' and replaced '{old_mask_name}' in the active mask group.")
        except Exception as e:
            self.set_status(f"Save and replace active subset failed: {type(e).__name__}: {e}")

    def _save_current_result_as_cluster_artifact(self, *, overwrite: bool) -> None:
        try:
            cleanup_state = self._ensure_state()
            if cleanup_state.get("input_mode") != "clusters":
                self.set_status("Saving a cleaned cluster artifact is only available for cluster cleanup inputs.")
                return
            if overwrite and not self.state.get("current_cluster_artifact_id"):
                self.set_status("No saved cluster artifact is active. Use 'Save as new cluster artifact' first.")
                return
            save_status = get_cleanup_cluster_artifact_save_status(self.state)
            project_name = self.state.get("current_project")
            if save_status.get("required_action") == "save_project":
                self.queue_project_recovery(
                    "save_spectral_cleanup_cluster_artifact",
                    "spectral_cleanup",
                    project_name_widget=self.cleanup_project_name_text,
                    status_message="This cleaned cluster artifact belongs to an unsaved session. Save the project first, then we'll continue 'Save cleaned cluster artifact'.",
                )
                return
            if not save_status.get("can_save"):
                self.set_status(save_status.get("message") or "Stabilize the current cluster artifact before saving the cleaned artifact.")
                return
            cluster_scope = self.get_current_cluster_scope()
            if cluster_scope is None:
                self.set_status("No active cluster source scope is available.")
                return
            artifact_name = (
                self.state.get("current_cluster_artifact_id")
                if overwrite
                else (self.cleanup_cluster_artifact_name_text.value.strip() or self._suggest_cluster_artifact_name())
            )
            if overwrite:
                confirm_key = ("cluster_artifact", project_name, artifact_name)
                if self.state.get("pending_overwrite_confirmation") != confirm_key:
                    self.state["pending_overwrite_confirmation"] = confirm_key
                    self.set_status(f"Will update cluster artifact: {artifact_name}. Click Update current cluster artifact again to confirm.")
                    return
            cleaned_label_map = np.asarray(cleanup_state["working_label_map"]).astype(int)
            cleaned_state = build_cleaned_cluster_state(
                self.get_cluster_state(),
                cleaned_label_map,
                operation_note=f"Spectral cleanup after {int(cleanup_state.get('iteration_count', 0))} iterations.",
                selected_cluster_ids=cleanup_state.get("selected_cluster_ids", []),
            )
            mean_spectra, mode_spectra = compute_cluster_cleanup_spectra(
                self.get_active_cube(),
                cleaned_label_map,
                cleanup_state.get("active_cluster_ids", []),
            )
            result = save_cluster_artifact_to_project(
                project_root=self.project_root,
                project_name=project_name,
                source_scope=cluster_scope["source_scope"],
                source_name=cluster_scope.get("source_name"),
                cluster_state=cleaned_state,
                roi_mask=cleanup_state.get("roi_mask"),
                cluster_label_map=cleaned_label_map,
                artifact_id=artifact_name,
                cluster_mean_spectra=mean_spectra,
                cluster_mode_spectra=mode_spectra,
                source_raw_path=self.state.get("raw_file_path"),
                spectra_mode=self.state.get("spectra_mode"),
                active_mask_context=self.state.get("active_mask_context"),
                active_mask_origin_map=self.state.get("active_mask_origin_map"),
                active_mask_overlap_mask=self.state.get("active_mask_overlap_mask"),
                extra_metadata={
                    "creation_method": "spectral_cleanup",
                    "active_mask_context": self.state.get("active_mask_context"),
                    "iteration_count": int(cleanup_state.get("iteration_count", 0)),
                    "threshold_mode": self._current_threshold_mode(),
                    "threshold_value": float(self._current_threshold_value()),
                    "selected_cluster_ids": list(cleanup_state.get("selected_cluster_ids", [])),
                },
                overwrite=overwrite,
            )
            saved_artifact_id = result.get("artifact_id", artifact_name)
            self.cleanup_cluster_artifact_name_text.value = saved_artifact_id
            app_cleanup_workflow.apply_saved_cluster_artifact_state(
                self.state,
                artifact_id=saved_artifact_id,
            )
            self.state["cluster_state"] = cleaned_state
            self.state["cluster_label_map"] = cleaned_label_map
            self.state["cluster_mean_spectra"] = mean_spectra
            self.state["cluster_mode_spectra"] = mode_spectra
            self.state["cluster_counts_by_id"] = {
                int(cluster_id): int((cleaned_label_map == int(cluster_id)).sum())
                for cluster_id in self.get_active_cluster_ids(cleaned_state)
            }
            self.state["cluster_dirty"] = False
            self.state["pending_overwrite_confirmation"] = None
            self.clear_pending_project_action()
            self.refresh_masks()
            self.refresh_cluster_artifacts()
            self.sync_saved_artifact_selection(
                project_name=project_name,
                mask_name=self.state.get("current_mask_name"),
                artifact_id=saved_artifact_id,
            )
            self.update_summary()
            self.refresh_visible_ui()
            verb = "Updated" if overwrite else "Saved"
            self.set_status(f"{verb} cleaned cluster artifact '{saved_artifact_id}'.")
        except Exception as e:
            self.set_status(f"Save cleaned cluster artifact failed: {type(e).__name__}: {e}")

    def save_current_result_as_cluster_artifact(self, _=None) -> None:
        self._save_current_result_as_cluster_artifact(overwrite=False)

    def update_current_cluster_artifact_from_result(self, _=None) -> None:
        self._save_current_result_as_cluster_artifact(overwrite=True)
