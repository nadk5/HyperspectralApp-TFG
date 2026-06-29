"""Clustering-stage controller callbacks."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

import app.cluster_workflow as app_cluster_workflow
from app.save_rules import get_cluster_artifact_save_status
from clustering.algorithms import cluster_roi_by_spectra
from masks.active import summarize_clusters_by_source_mask
from storage.cluster_store import load_cluster_artifact, save_cluster_artifact_to_project
from storage.mask_store import save_mask_to_project
from storage.project_paths import get_new_york_timestamp
from visualization.clusters import plot_cluster_mean_spectra_figure, plot_cluster_overlay_figure


class ClusteringController:
    """Own save/load flows for prepared cluster selections and artifacts."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        cluster_service,
        cluster_button,
        merge_clusters_button,
        recluster_subset_button,
        reset_clustering_button,
        cluster_count_slider,
        cluster_method_dropdown=None,
        cluster_normalize_checkbox,
        cluster_show_mean_checkbox,
        cluster_show_mode_checkbox,
        cluster_view_toggle,
        cluster_overlay_alpha_slider,
        apply_cluster_selection_button,
        apply_cluster_name_changes_button,
        save_prepared_mask_button,
        update_prepared_mask_button=None,
        save_cluster_artifact_button,
        update_cluster_artifact_button=None,
        load_cluster_artifact_button,
        button_loading: Callable[[Any, str], AbstractContextManager],
        set_status: Callable[[str], None],
        get_active_cube: Callable[[], Any],
        get_base_preparation_mask: Callable[[], Any],
        get_checked_cluster_ids: Callable[[Any | None], list[int]],
        build_cluster_state_from_initial_result: Callable[[Any], Any],
        apply_cluster_state: Callable[[Any, bool], None],
        clear_analysis_cache: Callable[[], None],
        apply_spectrum_display_mode: Callable[[str], None],
        render_cluster_controls: Callable[[], None],
        display_tool_figures: Callable[..., None],
        get_selected_tool_id: Callable[[], str],
        has_loaded_dataset: Callable[[], bool],
        has_analysis_area: Callable[[], bool],
        queue_project_recovery_for_clustering: Callable[[str], None],
        has_cluster_state: Callable[[], bool],
        get_active_mask: Callable[[], Any],
        get_cluster_state: Callable[[], Any],
        sync_analysis_mask_from_clusters: Callable[..., None],
        get_active_cluster_ids: Callable[[Any | None], list[int]],
        get_visible_cluster_ids: Callable[[Any | None], list[int]],
        get_analysis_cluster_ids: Callable[[Any | None], list[int]],
        get_cluster_display_name: Callable[[int, Any | None], str],
        get_cluster_color: Callable[[int, Any | None], Any],
        get_cluster_colors: Callable[[list[int], Any | None], list[Any]],
        get_cluster_operation_history: Callable[[Any | None], list[Any]],
        get_base_mask: Callable[[], Any],
        get_current_cluster_scope: Callable[[], dict[str, Any] | None],
        get_ui_figure_size: Callable[..., tuple[float, float]],
        refresh_cluster_action_options: Callable[[], None],
        set_base_mask: Callable[..., Any],
        clear_prepare_cache: Callable[..., None],
        compute_buffered_mask: Callable[[], None],
        update_spectra_selector: Callable[[], None],
        update_summary: Callable[[], None],
        refresh_visible_ui: Callable[[], None],
        redraw_current_view: Callable[[str], None],
        sync_analysis_target_mode: Callable[[], str],
        sync_analysis_area_mode_default: Callable[..., str],
        restore_cluster_bundle: Callable[[dict[str, Any], bool], None],
        get_pending_project_action: Callable[[], dict[str, Any] | None],
        clear_pending_project_action: Callable[[], None],
        refresh_masks: Callable[[], None],
        refresh_cluster_artifacts: Callable[[], None],
        sync_saved_artifact_selection: Callable[..., None],
        set_active_masks_from_names: Callable[[list[str]], dict[str, Any]],
        refresh_active_mask_widgets: Callable[[], None],
        continue_save_analysis_run: Callable[[], None],
        derived_mask_name_text,
        selection_replace_mask_dd,
        cluster_artifact_name_text,
        saved_cluster_artifact_dd,
        mask_selection_mode_toggle,
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.cluster_service = cluster_service
        self.cluster_button = cluster_button
        self.merge_clusters_button = merge_clusters_button
        self.recluster_subset_button = recluster_subset_button
        self.reset_clustering_button = reset_clustering_button
        self.cluster_count_slider = cluster_count_slider
        self.cluster_method_dropdown = cluster_method_dropdown
        self.cluster_normalize_checkbox = cluster_normalize_checkbox
        self.cluster_show_mean_checkbox = cluster_show_mean_checkbox
        self.cluster_show_mode_checkbox = cluster_show_mode_checkbox
        self.cluster_view_toggle = cluster_view_toggle
        self.cluster_overlay_alpha_slider = cluster_overlay_alpha_slider
        self.apply_cluster_selection_button = apply_cluster_selection_button
        self.apply_cluster_name_changes_button = apply_cluster_name_changes_button
        self.save_prepared_mask_button = save_prepared_mask_button
        self.update_prepared_mask_button = update_prepared_mask_button
        self.save_cluster_artifact_button = save_cluster_artifact_button
        self.update_cluster_artifact_button = update_cluster_artifact_button
        self.load_cluster_artifact_button = load_cluster_artifact_button
        self.button_loading = button_loading
        self.set_status = set_status
        self.get_active_cube = get_active_cube
        self.get_base_preparation_mask = get_base_preparation_mask
        self.get_checked_cluster_ids = get_checked_cluster_ids
        self.build_cluster_state_from_initial_result = build_cluster_state_from_initial_result
        self.apply_cluster_state = apply_cluster_state
        self.clear_analysis_cache = clear_analysis_cache
        self.apply_spectrum_display_mode = apply_spectrum_display_mode
        self.render_cluster_controls = render_cluster_controls
        self.display_tool_figures = display_tool_figures
        self.get_selected_tool_id = get_selected_tool_id
        self.has_loaded_dataset = has_loaded_dataset
        self.has_analysis_area = has_analysis_area
        self.queue_project_recovery_for_clustering = queue_project_recovery_for_clustering
        self.has_cluster_state = has_cluster_state
        self.get_active_mask = get_active_mask
        self.get_cluster_state = get_cluster_state
        self.sync_analysis_mask_from_clusters = sync_analysis_mask_from_clusters
        self.get_active_cluster_ids = get_active_cluster_ids
        self.get_visible_cluster_ids = get_visible_cluster_ids
        self.get_analysis_cluster_ids = get_analysis_cluster_ids
        self.get_cluster_display_name = get_cluster_display_name
        self.get_cluster_color = get_cluster_color
        self.get_cluster_colors = get_cluster_colors
        self.get_cluster_operation_history = get_cluster_operation_history
        self.get_base_mask = get_base_mask
        self.get_current_cluster_scope = get_current_cluster_scope
        self.get_ui_figure_size = get_ui_figure_size
        self.refresh_cluster_action_options = refresh_cluster_action_options
        self.set_base_mask = set_base_mask
        self.clear_prepare_cache = clear_prepare_cache
        self.compute_buffered_mask = compute_buffered_mask
        self.update_spectra_selector = update_spectra_selector
        self.update_summary = update_summary
        self.refresh_visible_ui = refresh_visible_ui
        self.redraw_current_view = redraw_current_view
        self.sync_analysis_target_mode = sync_analysis_target_mode
        self.sync_analysis_area_mode_default = sync_analysis_area_mode_default
        self.restore_cluster_bundle = restore_cluster_bundle
        self.get_pending_project_action = get_pending_project_action
        self.clear_pending_project_action = clear_pending_project_action
        self.refresh_masks = refresh_masks
        self.refresh_cluster_artifacts = refresh_cluster_artifacts
        self.sync_saved_artifact_selection = sync_saved_artifact_selection
        self.set_active_masks_from_names = set_active_masks_from_names
        self.refresh_active_mask_widgets = refresh_active_mask_widgets
        self.continue_save_analysis_run = continue_save_analysis_run
        self.derived_mask_name_text = derived_mask_name_text
        self.selection_replace_mask_dd = selection_replace_mask_dd
        self.cluster_artifact_name_text = cluster_artifact_name_text
        self.saved_cluster_artifact_dd = saved_cluster_artifact_dd
        self.mask_selection_mode_toggle = mask_selection_mode_toggle

    def get_clustering_method(self) -> str:
        widget = getattr(self, "cluster_method_dropdown", None)
        value = getattr(widget, "value", "kmeans") if widget is not None else "kmeans"
        value = str(value or "kmeans").strip().lower()
        return "sam" if value == "sam" else "kmeans"

    def get_cluster_normalize_value(self) -> bool:
        if self.get_clustering_method() == "sam":
            return True
        return bool(self.cluster_normalize_checkbox.value)

    def sync_spectrum_display_checkboxes(self) -> None:
        mode = self.state.get("spectrum_display_mode", "both")
        if mode == "mean":
            self.cluster_show_mean_checkbox.value = True
            self.cluster_show_mode_checkbox.value = False
        elif mode == "mode":
            self.cluster_show_mean_checkbox.value = False
            self.cluster_show_mode_checkbox.value = True
        else:
            self.cluster_show_mean_checkbox.value = True
            self.cluster_show_mode_checkbox.value = True

    def apply_spectrum_display_selection(self, change=None) -> None:
        if change is not None and change.get("name") != "value":
            return
        show_mean = bool(self.cluster_show_mean_checkbox.value)
        show_mode = bool(self.cluster_show_mode_checkbox.value)
        if not show_mean and not show_mode:
            owner = change.get("owner") if isinstance(change, dict) else None
            if owner is self.cluster_show_mean_checkbox:
                self.cluster_show_mode_checkbox.value = True
            else:
                self.cluster_show_mean_checkbox.value = True
            return
        mode = "both" if show_mean and show_mode else ("mean" if show_mean else "mode")
        if self.state.get("spectrum_display_mode") == mode:
            self.render_cluster_controls()
            return
        self.apply_spectrum_display_mode(mode)
        self.sync_spectrum_display_checkboxes()

    def apply_overlay_alpha(self, change=None) -> None:
        if change is not None and change.get("name") != "value":
            return
        try:
            new_alpha = float(
                self.cluster_overlay_alpha_slider.value
                if change is None
                else change.get("new", self.cluster_overlay_alpha_slider.value)
            )
        except Exception:
            new_alpha = float(self.cluster_overlay_alpha_slider.value)
        new_alpha = min(1.0, max(0.0, new_alpha))
        previous_alpha = float(self.state.get("cluster_overlay_alpha", 0.8) or 0.8)
        self.state["cluster_overlay_alpha"] = new_alpha
        if abs(previous_alpha - new_alpha) < 1e-9:
            return
        self.render_cluster_output_figures(force=True)

    def get_overlay_alpha(self) -> float:
        try:
            alpha = float(self.state.get("cluster_overlay_alpha", self.cluster_overlay_alpha_slider.value))
        except Exception:
            alpha = float(self.cluster_overlay_alpha_slider.value)
        return min(1.0, max(0.0, alpha))

    def get_output_signature(self):
        state = self.get_cluster_state()
        active_ids = self.get_active_cluster_ids(state)
        visible_ids = self.get_visible_cluster_ids(state)
        return (
            "clustering",
            bool(self.has_cluster_state()),
            id(self.state.get("false_rgb")),
            id(self.get_base_preparation_mask()),
            id(self.state.get("roi_mask")),
            id(self.state.get("cluster_label_map")),
            tuple(int(v) for v in active_ids),
            tuple(int(v) for v in visible_ids),
            tuple(self.get_cluster_display_name(cluster_id, state) for cluster_id in visible_ids),
            tuple(self.get_cluster_color(cluster_id, state) for cluster_id in visible_ids),
            self.state.get("spectrum_display_mode"),
            self.cluster_view_toggle.value,
            round(self.get_overlay_alpha(), 2),
            id(self.state.get("cluster_mean_spectra")),
            id(self.state.get("cluster_mode_spectra")),
            id(self.state.get("waves")),
        )

    def build_map_controls(self):
        self.cluster_view_toggle.layout.width = "auto"
        self.cluster_overlay_alpha_slider.layout.width = "220px"
        return widgets.HBox(
            [
                widgets.HTML("<span style='font-weight:700;color:#172f2a;'>Controls</span>"),
                self.cluster_view_toggle,
                self.cluster_overlay_alpha_slider,
            ],
            layout=widgets.Layout(
                flex_flow="row wrap",
                gap="8px",
                align_items="center",
                margin="2px 0 6px",
            ),
        )

    def build_spectra_controls(self):
        return widgets.HBox(
            [
                widgets.HTML("<span style='font-weight:700;color:#172f2a;'>Spectra</span>"),
                self.cluster_show_mean_checkbox,
                self.cluster_show_mode_checkbox,
            ],
            layout=widgets.Layout(
                flex_flow="row wrap",
                gap="10px",
                align_items="center",
                margin="4px 0 2px",
            ),
        )

    def build_output_figures(self):
        if not self.has_loaded_dataset() or not self.has_analysis_area():
            return []
        state = self.get_cluster_state()
        if self.has_cluster_state():
            visible_cluster_ids = self.get_visible_cluster_ids(state)
            figures = []
            figures.append(plot_cluster_overlay_figure(
                self.state.get("false_rgb"),
                self.state.get("roi_mask"),
                self.state.get("cluster_label_map"),
                cluster_names=[self.get_cluster_display_name(cid, state) for cid in visible_cluster_ids],
                selected_clusters=visible_cluster_ids,
                cluster_colors=self.get_cluster_colors(visible_cluster_ids, state),
                overlay_alpha=self.get_overlay_alpha(),
                full_view=(self.cluster_view_toggle.value == "full"),
            ))
            figures.append(self.build_map_controls())
            cluster_mean_spectra = self.state.get("cluster_mean_spectra")
            cluster_mode_spectra = self.state.get("cluster_mode_spectra")
            waves = self.state.get("waves")
            if cluster_mean_spectra is not None and waves is not None:
                active_cluster_ids = self.get_active_cluster_ids(state)
                active_index_by_id = {cluster_id: idx for idx, cluster_id in enumerate(active_cluster_ids)}
                visible_indices = [active_index_by_id[cid] for cid in visible_cluster_ids if cid in active_index_by_id]
                visible_spectra = (
                    cluster_mean_spectra[visible_indices]
                    if len(visible_indices) > 0
                    else np.empty((0, len(waves)))
                )
                visible_mode_spectra = (
                    cluster_mode_spectra[visible_indices]
                    if cluster_mode_spectra is not None and len(visible_indices) > 0
                    else None
                )
                figures.append(self.build_spectra_controls())
                figures.append(plot_cluster_mean_spectra_figure(
                    waves,
                    visible_spectra,
                    cluster_names=[self.get_cluster_display_name(cid, state) for cid in visible_cluster_ids],
                    cluster_colors=self.get_cluster_colors(visible_cluster_ids, state),
                    cluster_mode_spectra=visible_mode_spectra,
                    display_mode=self.state.get("spectrum_display_mode"),
                    excluded_wavelength_ranges=self.state.get("excluded_wavelength_ranges"),
                ))
            return [figure for figure in figures if figure is not None]

        false_rgb = self.state.get("false_rgb")
        base_mask = self.get_base_preparation_mask()
        if false_rgb is not None and base_mask is not None:
            with plt.ioff():
                fig, ax = plt.subplots(figsize=self.get_ui_figure_size(false_rgb.shape))
            ax.imshow(false_rgb, interpolation="nearest")
            ax.imshow(
                np.where(np.asarray(base_mask).astype(bool), 1.0, np.nan),
                cmap="Greens",
                alpha=0.25,
                interpolation="nearest",
            )
            ax.set_title("Active mask")
            ax.axis("off")
            fig.tight_layout()
            return [fig]
        return []

    def render_cluster_output_figures(self, *, force=False) -> None:
        if self.get_selected_tool_id() != "clustering":
            return
        signature = self.get_output_signature()
        if (
            not force
            and self.state.get("tool_output_owner") == "clustering"
            and self.state.get("tool_output_signature") == signature
            and self.state.get("tool_output_figs")
        ):
            return
        self.display_tool_figures(
            "Clustering output",
            self.build_output_figures(),
            owner="clustering",
            signature=signature,
        )

    def update_pending_selection(self, selection_ids) -> None:
        app_cluster_workflow.update_pending_cluster_selection(self.state, selection_ids)

    def apply_checked_clusters(self, checked_cluster_ids) -> None:
        state = self.get_cluster_state()
        if not state:
            return
        app_cluster_workflow.apply_visible_cluster_selection(
            self.state,
            self.cluster_service,
            checked_cluster_ids,
        )
        self.state["cluster_dirty"] = True
        self.sync_analysis_mask_from_clusters(mark_dirty=True)
        self.clear_prepare_cache(retain_corrected_cube=True)
        self.compute_buffered_mask()
        self.update_summary()
        self.refresh_visible_ui()
        self.set_status(f"Showing {len(checked_cluster_ids)} checked clusters. Unchecked clusters are hidden but not deleted.")

    def apply_pending_selection(self, _=None) -> None:
        pending = self.state.get("pending_cluster_selection")
        if pending is None:
            pending = self.get_visible_cluster_ids(self.get_cluster_state())
        self.apply_checked_clusters(pending)

    def update_name_apply_button(self) -> None:
        pending_edits = self.state.get("pending_cluster_name_edits") or {}
        self.apply_cluster_name_changes_button.disabled = not bool(pending_edits)
        self.apply_cluster_name_changes_button.button_style = "warning" if pending_edits else ""

    def update_pending_name(self, cluster_id, new_name) -> None:
        app_cluster_workflow.update_pending_cluster_name(
            self.state,
            self.cluster_service,
            cluster_id,
            new_name,
        )
        self.update_name_apply_button()

    def sync_current_analysis_labels(self) -> None:
        app_cluster_workflow.sync_current_analysis_cluster_labels(self.state, self.cluster_service)

    def apply_pending_name_changes(self, _=None) -> None:
        state = self.get_cluster_state()
        if not state:
            self.set_status("No cluster preparation is available.")
            return
        pending_edits = dict(self.state.get("pending_cluster_name_edits") or {})
        if not pending_edits:
            self.set_status("No pending cluster name changes to apply.")
            return
        changed_count = app_cluster_workflow.apply_pending_cluster_name_changes(
            self.state,
            self.cluster_service,
        )
        if changed_count:
            self.state["cluster_dirty"] = True
        self.update_name_apply_button()
        self.update_summary()
        self.refresh_visible_ui()
        self.set_status(f"Applied {changed_count} cluster name change{'s' if changed_count != 1 else ''}.")

    def cluster_roi(self, _=None) -> None:
        with self.button_loading(self.cluster_button, "Clustering mask...") as active:
            if not active:
                return
            cube = self.get_active_cube()
            waves = self.state.get("waves")
            roi_mask = self.get_base_preparation_mask()
            if cube is None or waves is None:
                self.set_status("Load a dataset first.")
                return
            if roi_mask is None or not np.asarray(roi_mask).astype(bool).any():
                self.set_status("No pixels are available for clustering.")
                return
            try:
                cluster_result = cluster_roi_by_spectra(
                    cube,
                    roi_mask,
                    n_clusters=int(self.cluster_count_slider.value),
                    normalize=self.get_cluster_normalize_value(),
                    random_state=0,
                    max_iter=25,
                    method=self.get_clustering_method(),
                    included_band_mask=self.state.get("included_wavelength_mask"),
                    wavelength_exclusion_metadata=self.state.get("excluded_wavelength_metadata"),
                )
                cluster_state = self.build_cluster_state_from_initial_result(cluster_result)
                active_mask_context = self.state.get("active_mask_context")
                if active_mask_context:
                    cluster_state["source_mask_context"] = active_mask_context
                    origin_map = self.state.get("active_mask_origin_map")
                    if origin_map is not None:
                        cluster_state["cluster_source_summary"] = summarize_clusters_by_source_mask(
                            cluster_state["cluster_leaf_map"],
                            origin_map,
                            origin_labels=active_mask_context.get("origin_labels"),
                            cluster_ids=cluster_state.get("active_cluster_ids"),
                        )
                self.state["current_cluster_artifact_id"] = None
                self.apply_cluster_state(cluster_state, mark_dirty=True)
                if active_mask_context:
                    self.state["cluster_source_summary"] = list(cluster_state.get("cluster_source_summary") or [])
                self.state["prepare_started"] = True
                self.compute_buffered_mask()
                self.update_spectra_selector()
                self.update_summary()
                self.refresh_visible_ui()
                suggested = self.state["cluster_metadata"].get("suggested_main_cluster")
                clustering_parameters = self.state["cluster_metadata"].get("clustering_parameters") or {}
                method_label = "K-Means"
                if self.get_clustering_method() == "sam":
                    method_label = (
                        "optimized SAM / spectral angle"
                        if clustering_parameters.get("sam_optimized")
                        else "SAM / spectral angle"
                    )
                cluster_names = self.state.get("cluster_names") or []
                suggested_name = cluster_names[suggested] if suggested is not None and suggested < len(cluster_names) else "n/a"
                source_note = ""
                if active_mask_context and int(active_mask_context.get("active_mask_count", 0) or 0) > 1:
                    source_note = (
                        f" Combined pixels from {int(active_mask_context.get('active_mask_count', 0))} active masks; "
                        "source identity is preserved for per-mask summaries."
                    )
                exclusion_note = ""
                exclusion_metadata = clustering_parameters.get("wavelength_exclusion_metadata") or {}
                if int(exclusion_metadata.get("excluded_band_count", 0) or 0) > 0:
                    exclusion_note = (
                        f" Excluded {int(exclusion_metadata.get('excluded_band_count', 0)):,} wavelength bands "
                        "from clustering computation."
                    )
                self.set_status(
                    f"Active mask clustered into {self.cluster_count_slider.value} groups using "
                    f"{method_label}. "
                    f"Suggested main cluster: {suggested_name}.{source_note}{exclusion_note} "
                    "Adjust checked clusters in the Clustering tool."
                )
            except Exception as e:
                self.set_status(f"ROI clustering failed: {type(e).__name__}: {e}")

    def merge_selected_clusters(self, _=None) -> None:
        with self.button_loading(self.merge_clusters_button, "Merging clusters...") as active:
            if not active:
                return
            state = self.get_cluster_state()
            if not state:
                self.set_status("No cluster preparation is available.")
                return
            cluster_ids = self.get_checked_cluster_ids(state)
            if len(cluster_ids) < 2:
                self.set_status("Select at least two checked clusters to merge.")
                return
            try:
                new_state, target_id, absorbed_ids = self.cluster_service.merge_clusters(state, cluster_ids)
                self.apply_cluster_state(new_state, mark_dirty=True)
                self.clear_analysis_cache()
                self.compute_buffered_mask()
                self.update_summary()
                self.refresh_visible_ui()
                self.set_status(
                    f"Merged {len(absorbed_ids) + 1} checked clusters into {self.get_cluster_display_name(target_id, new_state)}."
                )
            except Exception as e:
                self.set_status(f"Merge checked clusters failed: {type(e).__name__}: {e}")

    def recluster_selected_subset(self, recluster_subset: Callable[..., Any], _=None) -> None:
        with self.button_loading(self.recluster_subset_button, "Re-clustering subset...") as active:
            if not active:
                return
            cluster_ids = self.get_checked_cluster_ids()
            if not cluster_ids:
                self.set_status("Check one or more clusters to re-cluster.")
                return
            try:
                new_state = recluster_subset(
                    cluster_ids,
                    n_clusters=int(self.cluster_count_slider.value),
                    normalize=self.get_cluster_normalize_value(),
                    mode="recluster",
                    method=self.get_clustering_method(),
                    included_band_mask=self.state.get("included_wavelength_mask"),
                    wavelength_exclusion_metadata=self.state.get("excluded_wavelength_metadata"),
                )
                self.apply_cluster_state(new_state, mark_dirty=True)
                self.clear_analysis_cache()
                self.compute_buffered_mask()
                self.update_summary()
                self.refresh_visible_ui()
                clustering_parameters = self.state.get("cluster_metadata", {}).get("clustering_parameters") or {}
                method_note = ""
                if self.get_clustering_method() == "sam" and clustering_parameters.get("sam_optimized"):
                    method_note = " using optimized SAM"
                self.set_status(
                    f"Re-clustered the pooled subset of {len(cluster_ids)} selected clusters into "
                    f"{self.cluster_count_slider.value} new clusters{method_note}."
                )
            except Exception as e:
                self.set_status(f"Re-cluster selected subset failed: {type(e).__name__}: {e}")

    def discard_selected_clusters(self, _=None) -> None:
        state = self.get_cluster_state()
        if not state:
            self.set_status("No cluster preparation is available.")
            return
        try:
            checked_cluster_ids = self.get_checked_cluster_ids(state)
            if not checked_cluster_ids:
                self.set_status("Check at least one cluster to keep before deleting unchecked clusters.")
                return
            new_state, deleted_cluster_ids = self.cluster_service.delete_unchecked_clusters(
                state,
                checked_cluster_ids=checked_cluster_ids,
            )
            self.apply_cluster_state(new_state, mark_dirty=True)
            self.clear_analysis_cache()
            self.compute_buffered_mask()
            self.update_summary()
            self.refresh_visible_ui()
            self.set_status(f"Deleted {len(deleted_cluster_ids)} unchecked clusters from the current working set.")
        except Exception as e:
            self.set_status(f"Delete unchecked clusters failed: {type(e).__name__}: {e}")

    def use_selected_as_working_subset(self, _=None) -> None:
        cluster_ids = self.get_visible_cluster_ids()
        state = self.get_cluster_state()
        try:
            new_state = self.cluster_service.set_working_subset(state, cluster_ids)
            self.apply_cluster_state(new_state, mark_dirty=True)
            self.clear_analysis_cache()
            self.refresh_visible_ui()
            self.set_status("Selected clusters are now the working subset.")
        except Exception as e:
            self.set_status(f"Set working subset failed: {type(e).__name__}: {e}")

    def reset_working_subset(self, _=None) -> None:
        state = self.get_cluster_state()
        if not state:
            self.set_status("No cluster preparation is available.")
            return
        new_state = self.cluster_service.reset_working_subset(state)
        self.apply_cluster_state(new_state, mark_dirty=True)
        self.refresh_visible_ui()
        self.set_status("Working subset reset to the full ROI. All active clusters are visible again.")

    def reset_clustering(self, _=None) -> None:
        with self.button_loading(self.reset_clustering_button, "Resetting...") as active:
            if not active:
                return
            if not self.has_cluster_state():
                self.set_status("No cluster preparation is available to reset.")
                return
            self.state.clear_cluster_state(reset_mode=False)
            if self.state.get("base_mask") is not None:
                self.state["analysis_mask"] = self.state["base_mask"].copy()
                self.state["full_mask"] = self.state["base_mask"].copy()
            self.state["mask_selection_mode"] = "manual"
            self.state["prepare_started"] = bool(
                self.state.get("last_prepare_result") is not None or self.state.get("spike_outlier_df") is not None
            )
            self.mask_selection_mode_toggle.value = "manual"
            self.sync_analysis_area_mode_default(prefer_clusters=False)
            self.clear_analysis_cache()
            self.update_summary()
            self.refresh_visible_ui()
            self.set_status("Clustering reset. The base mask is active again, so you can cluster from scratch.")

    def set_selection_as_active_mask(self, _=None) -> None:
        self.save_prepared_selection_and_apply_as_current(_)

    def _prepared_selection_metadata(self, prepared_mask, *, apply_mode, replaced_mask_name=None) -> dict[str, Any]:
        state = self.get_cluster_state()
        selected_ids = self.get_analysis_cluster_ids(state)
        base_mask = self.get_base_mask()
        return {
            "source_type": "cluster_export",
            "creation_method": "cluster_export",
            "source_project": self.state["current_project"],
            "source_mask_name": self.state.get("current_mask_name"),
            "active_mask_context": self.state.get("active_mask_context"),
            "source_mask_mode": self.state.get("active_mask_mode"),
            "source_cluster_artifact": self.state.get("current_cluster_artifact_id"),
            "source_cluster_artifact_id": self.state.get("current_cluster_artifact_id"),
            "selected_cluster_ids": selected_ids,
            "selected_cluster_names": [self.get_cluster_display_name(cid, state) for cid in selected_ids],
            "clustering_parameters": {
                "clustering_method": (state or {}).get("clustering_method", self.get_clustering_method()),
                "normalize": bool((state or {}).get("normalize", self.cluster_normalize_checkbox.value)),
                "normalization_used": bool((state or {}).get("normalization_used", (state or {}).get("normalize", self.cluster_normalize_checkbox.value))),
                "operation_count": len(self.get_cluster_operation_history(state)),
            },
            "original_active_masks_used_for_clustering": self.state.get("active_mask_context"),
            "raw_image_path": self.state.get("raw_file_path"),
            "created_at": get_new_york_timestamp(),
            "exported_at": get_new_york_timestamp(),
            "apply_mode": apply_mode,
            "replaced_mask_name": replaced_mask_name,
            "prepared_pixel_count": int(np.asarray(prepared_mask).astype(bool).sum()),
            "base_pixel_count": int(np.asarray(base_mask).astype(bool).sum()) if base_mask is not None else None,
        }

    def _save_prepared_selection_mask(self, *, apply_mode: str):
        if not self.has_cluster_state():
            raise ValueError("Create a cluster preparation first, then save the checked selection as a mask.")
        if self.state["current_project"] is None:
            pending_kind = {
                "save": "save_prepared_selection_as_mask",
                "apply_current": "save_prepared_selection_as_mask_apply_current",
                "replace_subset": "save_prepared_selection_as_mask_replace_subset",
            }.get(apply_mode, "save_prepared_selection_as_mask")
            self.queue_project_recovery_for_clustering(pending_kind)
            return None
        mask_name = self.derived_mask_name_text.value.strip()
        if mask_name == "":
            raise ValueError("Enter a new mask name for the selected clusters.")
        prepared_mask = self.get_active_mask()
        if prepared_mask is None or not np.asarray(prepared_mask).astype(bool).any():
            raise ValueError("The current prepared selection is empty. Check at least one cluster before saving.")
        replaced_mask_name = self.selection_replace_mask_dd.value if apply_mode == "replace_subset" else None
        metadata = self._prepared_selection_metadata(
            prepared_mask,
            apply_mode=apply_mode,
            replaced_mask_name=replaced_mask_name,
        )
        result = save_mask_to_project(
            project_root=self.project_root,
            project_name=self.state["current_project"],
            cube_data=self.state["cube_data"],
            waves=self.state["waves"],
            full_mask=prepared_mask,
            raw_file_path=self.state["raw_file_path"],
            mask_name=mask_name,
            mask_metadata=metadata,
        )
        saved_mask_name = result.get("mask_name", mask_name)
        self.derived_mask_name_text.value = saved_mask_name
        self.refresh_masks()
        self.refresh_cluster_artifacts()
        self.sync_saved_artifact_selection(
            project_name=self.state["current_project"],
            mask_name=saved_mask_name,
        )
        return result

    def save_prepared_selection_as_mask(self, _=None) -> None:
        with self.button_loading(self.save_prepared_mask_button, "Saving selection...") as active:
            if not active:
                return
            try:
                result = self._save_prepared_selection_mask(apply_mode="save")
                if result is None:
                    return
                saved_mask_name = result.get("mask_name", self.derived_mask_name_text.value.strip())
                self.update_summary()
                self.refresh_visible_ui()
                self.redraw_current_view("Current dataset view")
                self.set_status(
                    f"Saved selected clusters as mask '{saved_mask_name}'. It is available from the project mask list."
                )
            except Exception as e:
                self.set_status(f"Save prepared selection failed: {type(e).__name__}: {e}")

    def save_prepared_selection_and_apply_as_current(self, _=None) -> None:
        try:
            result = self._save_prepared_selection_mask(apply_mode="apply_current")
            if result is None:
                return
            saved_mask_name = result.get("mask_name", self.derived_mask_name_text.value.strip())
            self.state.clear_cluster_state(reset_mode=False)
            self.set_active_masks_from_names([saved_mask_name])
            self.state["mask_selection_mode"] = "manual"
            self.mask_selection_mode_toggle.value = "manual"
            self.sync_analysis_target_mode()
            self.clear_prepare_cache(retain_corrected_cube=True)
            self.compute_buffered_mask()
            self.refresh_active_mask_widgets()
            self.update_summary()
            self.refresh_visible_ui()
            self.redraw_current_view("Current dataset view")
            self.set_status(f"Saved selected clusters as mask '{saved_mask_name}' and set it as the current active mask.")
        except Exception as e:
            self.set_status(f"Save selected clusters and apply failed: {type(e).__name__}: {e}")

    def save_prepared_selection_and_replace_active_subset(self, _=None) -> None:
        try:
            old_mask_name = self.selection_replace_mask_dd.value
            active_names = list((self.state.get("active_mask_context") or {}).get("active_mask_names") or [])
            if not old_mask_name or old_mask_name not in active_names or len(active_names) <= 1:
                self.set_status("Replacing a subset is only available inside a multi-mask active group.")
                return
            result = self._save_prepared_selection_mask(apply_mode="replace_subset")
            if result is None:
                return
            saved_mask_name = result.get("mask_name", self.derived_mask_name_text.value.strip())
            replacement_names = [saved_mask_name if name == old_mask_name else name for name in active_names]
            self.state.clear_cluster_state(reset_mode=False)
            self.set_active_masks_from_names(replacement_names)
            self.state["mask_selection_mode"] = "manual"
            self.mask_selection_mode_toggle.value = "manual"
            self.sync_analysis_target_mode()
            self.clear_prepare_cache(retain_corrected_cube=True)
            self.compute_buffered_mask()
            self.refresh_active_mask_widgets()
            self.update_summary()
            self.refresh_visible_ui()
            self.redraw_current_view("Active joint mask")
            self.set_status(f"Saved selected clusters as mask '{saved_mask_name}' and replaced '{old_mask_name}' in the active mask group.")
        except Exception as e:
            self.set_status(f"Save selected clusters and replace subset failed: {type(e).__name__}: {e}")

    def update_current_mask_from_prepared_selection(self, _=None) -> None:
        try:
            if not self.has_cluster_state():
                self.set_status("Create a cluster preparation first, then update the current mask.")
                return
            project_name = self.state.get("current_project")
            mask_name = self.state.get("current_mask_name")
            if not project_name or not mask_name:
                self.set_status("No saved current mask is available to update. Use 'Save Mask As...' first.")
                return
            prepared_mask = self.get_active_mask()
            if prepared_mask is None or not np.asarray(prepared_mask).astype(bool).any():
                self.set_status("The current prepared selection is empty. Check at least one cluster before updating the mask.")
                return
            confirm_key = ("mask", project_name, mask_name)
            if self.state.get("pending_overwrite_confirmation") != confirm_key:
                self.state["pending_overwrite_confirmation"] = confirm_key
                self.set_status(f"Will update mask: {mask_name}. Click Update current mask again to confirm.")
                return
            metadata = self._prepared_selection_metadata(
                prepared_mask,
                apply_mode="update_current",
                replaced_mask_name=mask_name,
            )
            result = save_mask_to_project(
                project_root=self.project_root,
                project_name=project_name,
                cube_data=self.state["cube_data"],
                waves=self.state["waves"],
                full_mask=prepared_mask,
                raw_file_path=self.state["raw_file_path"],
                mask_name=mask_name,
                mask_metadata=metadata,
                overwrite=True,
            )
            saved_mask_name = result.get("mask_name", mask_name)
            self.state["current_mask_name"] = saved_mask_name
            self.state["mask_dirty"] = False
            self.state["pending_overwrite_confirmation"] = None
            self.refresh_masks()
            self.refresh_cluster_artifacts()
            self.sync_saved_artifact_selection(project_name=project_name, mask_name=saved_mask_name)
            self.update_summary()
            self.refresh_visible_ui()
            self.redraw_current_view("Current dataset view")
            self.set_status(f"Updated current mask '{saved_mask_name}' from the prepared cluster selection.")
        except Exception as e:
            self.set_status(f"Update current mask failed: {type(e).__name__}: {e}")

    def _save_cluster_artifact(self, *, overwrite: bool) -> None:
        button = self.update_cluster_artifact_button if overwrite and self.update_cluster_artifact_button is not None else self.save_cluster_artifact_button
        loading_label = "Updating artifact..." if overwrite else "Saving artifact..."
        with self.button_loading(button, loading_label) as active:
            if not active:
                return
            state = self.get_cluster_state()
            if not state:
                self.set_status("Run clustering first, then save a cluster artifact.")
                return
            if overwrite and not self.state.get("current_cluster_artifact_id"):
                self.set_status("No saved cluster artifact is active. Use 'Save Artifact As...' first.")
                return
            save_status = get_cluster_artifact_save_status(self.state)
            project_name = self.state.get("current_project")
            cluster_scope = self.get_current_cluster_scope()
            if save_status.get("required_action") == "save_project" or not project_name or cluster_scope is None:
                self.queue_project_recovery_for_clustering("save_clustering_snapshot")
                return
            try:
                pending_action = self.get_pending_project_action()
                artifact_name = (
                    self.state.get("current_cluster_artifact_id")
                    if overwrite
                    else (self.cluster_artifact_name_text.value.strip() or None)
                )
                if overwrite:
                    confirm_key = ("cluster_artifact", project_name, artifact_name)
                    if self.state.get("pending_overwrite_confirmation") != confirm_key:
                        self.state["pending_overwrite_confirmation"] = confirm_key
                        self.set_status(f"Will update cluster artifact: {artifact_name}. Click Update Current Artifact again to confirm.")
                        return
                result = save_cluster_artifact_to_project(
                    project_root=self.project_root,
                    project_name=project_name,
                    source_scope=cluster_scope["source_scope"],
                    source_name=cluster_scope.get("source_name"),
                    cluster_state=state,
                    roi_mask=self.state.get("roi_mask"),
                    cluster_label_map=self.state.get("cluster_label_map"),
                    artifact_id=artifact_name,
                    cluster_mean_spectra=self.state.get("cluster_mean_spectra"),
                    cluster_mode_spectra=self.state.get("cluster_mode_spectra"),
                    source_raw_path=self.state.get("raw_file_path"),
                    spectra_mode=self.state.get("spectra_mode"),
                    active_mask_context=self.state.get("active_mask_context"),
                    active_mask_origin_map=self.state.get("active_mask_origin_map"),
                    active_mask_overlap_mask=self.state.get("active_mask_overlap_mask"),
                    extra_metadata={
                        "active_mask_context": self.state.get("active_mask_context"),
                        "cluster_source_summary": self.state.get("cluster_source_summary"),
                    },
                    overwrite=overwrite,
                )
                saved_artifact_id = result.get("artifact_id")
                self.state["current_cluster_artifact_id"] = saved_artifact_id
                self.state["current_cluster_source_scope"] = result.get("source_scope")
                self.state["current_cluster_source_name"] = result.get("source_name")
                self.state["cluster_dirty"] = False
                self.state["pending_overwrite_confirmation"] = None
                self.cluster_artifact_name_text.value = saved_artifact_id or ""
                analysis_context = self.state.get("current_analysis_context")
                if isinstance(analysis_context, dict):
                    analysis_input = dict(analysis_context.get("analysis_input") or {})
                    if analysis_context.get("area_mode") == "selected_clusters":
                        analysis_input["source_artifact_id"] = saved_artifact_id
                        analysis_input["source_scope"] = result.get("source_scope")
                        analysis_input["source_name"] = result.get("source_name")
                        analysis_context["analysis_input"] = analysis_input
                analysis_result = self.state.get("current_analysis_result")
                if isinstance(analysis_result, dict):
                    artifacts = dict(analysis_result.get("artifacts") or {})
                    cluster_dependency = dict(artifacts.get("cluster_region_dependency") or {})
                    if cluster_dependency:
                        cluster_dependency["source_artifact_id"] = saved_artifact_id
                        cluster_dependency["source_scope"] = result.get("source_scope")
                        cluster_dependency["source_name"] = result.get("source_name")
                        artifacts["cluster_region_dependency"] = cluster_dependency
                        analysis_result["artifacts"] = artifacts
                self.refresh_masks()
                self.refresh_cluster_artifacts()
                if saved_artifact_id is not None:
                    self.saved_cluster_artifact_dd.value = saved_artifact_id
                    self.sync_saved_artifact_selection(
                        project_name=project_name,
                        mask_name=self.state.get("current_mask_name"),
                        artifact_id=saved_artifact_id,
                    )
                self.refresh_visible_ui()
                if pending_action and pending_action.get("kind") == "save_analysis_run":
                    self.set_status("Cluster artifact saved. Continuing with 'Save analysis run'...")
                    self.continue_save_analysis_run()
                    return
                self.clear_pending_project_action()
                verb = "Updated" if overwrite else "Saved"
                self.set_status(f"{verb} cluster artifact '{saved_artifact_id}'.")
            except Exception as e:
                self.set_status(f"Save cluster artifact failed: {type(e).__name__}: {e}")

    def save_clustering_snapshot(self, _=None) -> None:
        self._save_cluster_artifact(overwrite=False)

    def update_current_cluster_artifact(self, _=None) -> None:
        self._save_cluster_artifact(overwrite=True)

    def load_saved_clustering(self, _=None) -> None:
        with self.button_loading(self.load_cluster_artifact_button, "Loading artifact...") as active:
            if not active:
                return
            project_name = self.state.get("current_project")
            cluster_scope = self.get_current_cluster_scope()
            artifact_id = self.saved_cluster_artifact_dd.value
            if not project_name or cluster_scope is None:
                self.set_status("Open a project-backed whole-image or mask workflow before loading a cluster artifact.")
                return
            if artifact_id in (None, ""):
                self.set_status("Choose a saved cluster artifact first.")
                return
            try:
                bundle = load_cluster_artifact(
                    self.project_root,
                    project_name,
                    cluster_scope["source_scope"],
                    cluster_scope.get("source_name"),
                    artifact_id,
                )
                self.restore_cluster_bundle(bundle, mark_dirty=False)
                self.state["current_cluster_artifact_id"] = artifact_id
                self.state["cluster_dirty"] = False
                self.state["mask_selection_mode"] = "clustered"
                self.mask_selection_mode_toggle.value = "clustered"
                self.sync_analysis_target_mode()
                self.compute_buffered_mask()
                self.update_summary()
                self.refresh_visible_ui()
                self.redraw_current_view("Current dataset view")
                self.set_status(f"Loaded cluster artifact '{artifact_id}'.")
            except Exception as e:
                self.set_status(f"Load cluster artifact failed: {type(e).__name__}: {e}")
