"""Data-stage controller callbacks."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import app.data_workflow as app_data_workflow
from hyperspectral_io import load_new_raw_dataset
from storage.project_store import validate_project_raw_path
from preprocess.wavelength_exclusions import (
    format_excluded_wavelength_ranges,
    included_wavelength_mask,
    parse_excluded_wavelength_ranges,
    wavelength_exclusion_metadata,
)

from ._rgb_cache import get_or_build_false_rgb


class DataController:
    """Own dataset and project-open flows."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        load_button,
        source_mode,
        browser_dir_text,
        folder_dd,
        raw_path_text,
        project_dd,
        mask_selection_mode_toggle,
        button_loading: Callable[[Any, str], AbstractContextManager],
        set_status: Callable[[str], None],
        disconnect_active_selector: Callable[[], None],
        clear_base_mask: Callable[[], None],
        restore_cluster_bundle: Callable[[Any, bool], None],
        clear_cluster_state: Callable[..., None],
        clear_pending_project_action: Callable[[], None],
        clear_prepare_cache: Callable[..., None],
        restore_project_despike_state: Callable[[str], dict[str, Any] | None],
        update_spectra_selector: Callable[[], None],
        update_summary: Callable[[], None],
        refresh_masks: Callable[[], None],
        refresh_cluster_artifacts: Callable[[], None],
        sync_project_dropdowns: Callable[[str | None], None],
        render_mask_save_controls: Callable[[], None],
        render_cluster_controls: Callable[[], None],
        render_analysis_area_controls: Callable[[], None],
        render_entry_content: Callable[[], None],
        render_object_tree: Callable[[], None],
        update_navigation: Callable[[], None],
        refresh_visible_ui: Callable[[], None],
        redraw_current_view: Callable[[str], None],
        set_workflow_mode: Callable[..., None],
        sync_analysis_target_mode: Callable[[], str],
        compute_buffered_mask: Callable[[], None],
        excluded_wavelength_ranges_text=None,
        wavelength_exclusions_status_html=None,
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.load_button = load_button
        self.source_mode = source_mode
        self.browser_dir_text = browser_dir_text
        self.folder_dd = folder_dd
        self.raw_path_text = raw_path_text
        self.project_dd = project_dd
        self.excluded_wavelength_ranges_text = excluded_wavelength_ranges_text
        self.wavelength_exclusions_status_html = wavelength_exclusions_status_html
        self.mask_selection_mode_toggle = mask_selection_mode_toggle
        self.button_loading = button_loading
        self.set_status = set_status
        self.disconnect_active_selector = disconnect_active_selector
        self.clear_base_mask = clear_base_mask
        self.restore_cluster_bundle = restore_cluster_bundle
        self.clear_cluster_state = clear_cluster_state
        self.clear_pending_project_action = clear_pending_project_action
        self.clear_prepare_cache = clear_prepare_cache
        self.restore_project_despike_state = restore_project_despike_state
        self.update_spectra_selector = update_spectra_selector
        self.update_summary = update_summary
        self.refresh_masks = refresh_masks
        self.refresh_cluster_artifacts = refresh_cluster_artifacts
        self.sync_project_dropdowns = sync_project_dropdowns
        self.render_mask_save_controls = render_mask_save_controls
        self.render_cluster_controls = render_cluster_controls
        self.render_analysis_area_controls = render_analysis_area_controls
        self.render_entry_content = render_entry_content
        self.render_object_tree = render_object_tree
        self.update_navigation = update_navigation
        self.refresh_visible_ui = refresh_visible_ui
        self.redraw_current_view = redraw_current_view
        self.set_workflow_mode = set_workflow_mode
        self.sync_analysis_target_mode = sync_analysis_target_mode
        self.compute_buffered_mask = compute_buffered_mask

    def _set_wavelength_exclusion_status(self) -> None:
        widget = self.wavelength_exclusions_status_html
        if widget is None:
            return
        metadata = self.state.get("excluded_wavelength_metadata") or {}
        ranges = self.state.get("excluded_wavelength_ranges") or []
        if not ranges:
            widget.value = "<i>No wavelength exclusions set.</i>"
            return
        range_text = format_excluded_wavelength_ranges(ranges)
        if metadata.get("total_band_count"):
            widget.value = (
                f"<span>Excluded from computation: <b>{range_text}</b> "
                f"({int(metadata.get('excluded_band_count', 0)):,} of "
                f"{int(metadata.get('total_band_count', 0)):,} bands).</span>"
            )
        else:
            widget.value = f"<span>Excluded from computation after load: <b>{range_text}</b>.</span>"

    def _install_wavelength_exclusions(self, ranges) -> None:
        self.state["excluded_wavelength_ranges"] = list(ranges)
        waves = self.state.get("waves")
        if waves is None:
            self.state["included_wavelength_mask"] = None
            self.state["excluded_wavelength_metadata"] = wavelength_exclusion_metadata([], ranges)
        else:
            self.state["included_wavelength_mask"] = included_wavelength_mask(waves, ranges)
            self.state["excluded_wavelength_metadata"] = wavelength_exclusion_metadata(waves, ranges)
        if self.excluded_wavelength_ranges_text is not None:
            self.excluded_wavelength_ranges_text.value = format_excluded_wavelength_ranges(ranges)
        self._set_wavelength_exclusion_status()

    def sync_wavelength_exclusions_for_loaded_dataset(self) -> None:
        ranges = self.state.get("excluded_wavelength_ranges") or []
        self._install_wavelength_exclusions(ranges)

    def apply_wavelength_exclusions(self, _=None) -> None:
        text = self.excluded_wavelength_ranges_text.value if self.excluded_wavelength_ranges_text is not None else ""
        try:
            ranges = parse_excluded_wavelength_ranges(text)
            self._install_wavelength_exclusions(ranges)
            if self.state.get("waves") is not None:
                self.clear_cluster_state(reset_mode=False)
                self.clear_prepare_cache(retain_corrected_cube=True)
                self.compute_buffered_mask()
                self.update_spectra_selector()
                self.refresh_cluster_artifacts()
                self.update_summary()
                self.refresh_visible_ui()
                self.render_cluster_controls()
                self.render_analysis_area_controls()
                self.redraw_current_view("Current dataset view")
            if ranges:
                metadata = self.state.get("excluded_wavelength_metadata") or {}
                if self.state.get("waves") is None:
                    self.set_status(
                        f"Wavelength exclusions set: {format_excluded_wavelength_ranges(ranges)}. "
                        "They will apply after a dataset is loaded."
                    )
                else:
                    self.set_status(
                        f"Applied wavelength exclusions: {format_excluded_wavelength_ranges(ranges)} "
                        f"({int(metadata.get('excluded_band_count', 0)):,} bands excluded from computation)."
                    )
            else:
                self.set_status("Cleared wavelength exclusions.")
        except Exception as e:
            self.set_status(f"Invalid wavelength exclusions: {e}")

    def clear_wavelength_exclusions(self, _=None) -> None:
        if self.excluded_wavelength_ranges_text is not None:
            self.excluded_wavelength_ranges_text.value = ""
        self.apply_wavelength_exclusions(_)

    def refresh_folder_browser(self, *_args) -> None:
        current_dir = self.browser_dir_text.value.strip() or "/"
        self.browser_dir_text.value = current_dir
        try:
            subdirs = sorted([
                name for name in os.listdir(current_dir)
                if os.path.isdir(os.path.join(current_dir, name))
            ])
            self.folder_dd.options = subdirs
            if subdirs:
                self.folder_dd.value = subdirs[0]
        except Exception:
            self.folder_dd.options = []

    def go_into_folder(self, _=None) -> None:
        current_dir = self.browser_dir_text.value.strip()
        selected = self.folder_dd.value
        if selected:
            self.browser_dir_text.value = os.path.join(current_dir, selected)
            self.refresh_folder_browser()

    def go_up_folder(self, _=None) -> None:
        current_dir = self.browser_dir_text.value.strip()
        if current_dir == "/":
            return
        parent = os.path.dirname(current_dir.rstrip("/")) or "/"
        self.browser_dir_text.value = parent
        self.refresh_folder_browser()

    def use_selected_folder_as_raw(self, _=None) -> None:
        current_dir = self.browser_dir_text.value.strip()
        selected = self.folder_dd.value
        if selected:
            self.raw_path_text.value = os.path.join(current_dir, selected, "raw")

    def open_project_context(self, _=None) -> None:
        project_name = self.project_dd.value
        if not project_name:
            self.set_status("Choose a project to open.")
            return
        self.disconnect_active_selector()
        try:
            raw_path = validate_project_raw_path(self.project_root, project_name)
            cube_data, waves = load_new_raw_dataset(raw_path)
        except Exception as e:
            if "Original raw dataset path not found" in str(e):
                self.set_status("Original raw dataset path not found. Please relink or restore the raw folder.")
                return
            self.set_status(f"Open project failed: {type(e).__name__}: {e}")
            return

        false_rgb = get_or_build_false_rgb(self.state, cube_data, waves)
        app_data_workflow.install_project_dataset(
            self.state,
            project_name=project_name,
            raw_path=raw_path,
            cube_data=cube_data,
            waves=waves,
            false_rgb=false_rgb,
        )
        self.sync_wavelength_exclusions_for_loaded_dataset()
        self.clear_base_mask()
        self.mask_selection_mode_toggle.value = "manual"
        self.clear_pending_project_action()
        self.sync_analysis_target_mode()
        self.clear_cluster_state(reset_mode=False)
        self.clear_prepare_cache()
        restored_despike = self.restore_project_despike_state(project_name)
        self.set_workflow_mode("new")
        self.sync_project_dropdowns(project_name)
        self.refresh_masks()
        self.update_spectra_selector()
        app_data_workflow.open_masks_step(self.state)
        self.render_mask_save_controls()
        self.render_cluster_controls()
        self.render_analysis_area_controls()
        self.render_entry_content()
        self.render_object_tree()
        self.update_navigation()
        self.redraw_current_view(f"Project: {project_name}")
        status_message = f"Project '{project_name}' opened. Whole image is active until a mask is selected or created."
        if restored_despike and restored_despike.get("loaded"):
            status_message += (
                f" Reconstructed the corrected cube from {int(restored_despike.get('correction_count', 0))} saved correction records and made it active."
            )
        elif restored_despike and restored_despike.get("available"):
            spike_count = int(restored_despike.get("spike_count", 0) or 0)
            if spike_count > 0:
                status_message += (
                    f" Saved spike diagnostics are available ({spike_count:,} records); load them from the Despiking tool when needed."
                )
        elif restored_despike and restored_despike.get("warning"):
            status_message += f" {restored_despike['warning']}"
        self.set_status(status_message)

    def load_dataset(self, _=None) -> None:
        with self.button_loading(self.load_button, "Loading dataset...") as active:
            if not active:
                return
            if self.source_mode.value != "new_raw":
                self.open_project_context()
                return
            self.disconnect_active_selector()
            try:
                raw_path = self.raw_path_text.value.strip()
                if raw_path == "":
                    self.set_status("Please provide a raw path first.")
                    return
                cube_data, waves = load_new_raw_dataset(raw_path)
                false_rgb = get_or_build_false_rgb(self.state, cube_data, waves)
                app_data_workflow.install_new_raw_dataset(
                    self.state,
                    raw_path=raw_path,
                    cube_data=cube_data,
                    waves=waves,
                    false_rgb=false_rgb,
                )
                self.sync_wavelength_exclusions_for_loaded_dataset()
                self.mask_selection_mode_toggle.value = "manual"
                self.clear_pending_project_action()
                self.set_workflow_mode("new")
                self.clear_base_mask()
                self.restore_cluster_bundle(None, mark_dirty=False)
                self.sync_analysis_target_mode()
                self.clear_prepare_cache()
                self.compute_buffered_mask()
                self.update_spectra_selector()
                self.refresh_cluster_artifacts()
                self.update_summary()
                self.refresh_visible_ui()
                self.redraw_current_view("Current dataset view")
                self.set_status("Dataset loaded. Whole image is active until a mask is selected or created.")
            except Exception as e:
                self.set_status(f"Load failed: {type(e).__name__}: {e}")
