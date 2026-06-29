"""Application-shell navigation and inspector controller."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ipywidgets as widgets
from IPython.display import clear_output, display

import app.workflow as app_workflow
import ui.layout as ui_layout
import ui.panels as ui_panels
import ui.presenters as ui_presenters
from visualization.clusters import plot_cluster_mean_spectra_figure, plot_cluster_overlay_figure


class AppShellController:
    """Own high-level shell navigation state transitions."""

    workflow_labels = ["Data", "Masks", "Despiking", "Clustering", "Spectral Cleanup", "Analysis", "Results"]
    tool_to_step = {
        "data": 0,
        "mask": 1,
        "despiking": 2,
        "clustering": 3,
        "spectral_cleanup": 4,
        "analysis": 5,
        "results": 6,
    }
    workflow_tab_to_tool = {
        "Data": "data",
        "Masks": "mask",
        "Despiking": "despiking",
        "Clustering": "clustering",
        "Spectral Cleanup": "spectral_cleanup",
        "Analysis": "analysis",
        "Results": "results",
    }

    def __init__(
        self,
        *,
        state,
        clear_tool_output: Callable[[], None],
        disconnect_active_selector: Callable[[], None],
        close_workspace_figure: Callable[[], None],
        set_workspace_header: Callable[..., None],
        close_all_figures: Callable[[], None],
        redraw_current_view: Callable[[str], None],
        get_max_unlocked_workflow_step: Callable[[], int],
        has_loaded_dataset: Callable[[], bool],
        workflow_controls,
        workflow_callbacks,
        render_analysis_step_summary: Callable[[], None],
        render_results_view: Callable[[], None],
        top_ribbon_output,
        right_inspector_output,
        left_sidebar_output,
        main_view_output,
        status_html,
        transient_output_widgets,
        workflow_nav_html,
        workflow_rail_html,
        next_step_button,
        close_inspector_button,
        pin_inspector_button,
        contents_toggle,
        mode_section,
        navigation_section,
        entry_content_output,
        object_tree_output,
        active_context_output,
        on_save_project: Callable[..., None],
    ) -> None:
        self.state = state
        self.clear_tool_output = clear_tool_output
        self.disconnect_active_selector = disconnect_active_selector
        self.close_workspace_figure = close_workspace_figure
        self.set_workspace_header = set_workspace_header
        self.close_all_figures = close_all_figures
        self.redraw_current_view = redraw_current_view
        self.get_max_unlocked_workflow_step = get_max_unlocked_workflow_step
        self.has_loaded_dataset = has_loaded_dataset
        self.workflow_controls = workflow_controls
        self.workflow_callbacks = workflow_callbacks
        self.render_analysis_step_summary = render_analysis_step_summary
        self.render_results_view = render_results_view
        self.top_ribbon_output = top_ribbon_output
        self.right_inspector_output = right_inspector_output
        self.left_sidebar_output = left_sidebar_output
        self.main_view_output = main_view_output
        self.status_html = status_html
        self.transient_output_widgets = tuple(transient_output_widgets)
        self.workflow_nav_html = workflow_nav_html
        self.workflow_rail_html = workflow_rail_html
        self.next_step_button = next_step_button
        self.close_inspector_button = close_inspector_button
        self.pin_inspector_button = pin_inspector_button
        self.contents_toggle = contents_toggle
        self.mode_section = mode_section
        self.navigation_section = navigation_section
        self.entry_content_output = entry_content_output
        self.object_tree_output = object_tree_output
        self.active_context_output = active_context_output
        self.on_save_project = on_save_project

    def get_selected_tool_id(self) -> str:
        return app_workflow.get_selected_tool_id(self.state)

    def get_disabled_tools(self) -> set[str]:
        return app_workflow.get_disabled_tools(self.state)

    def set_status(self, message: str) -> None:
        self.state.set_last_action(message)
        self.status_html.value = (
            "<div style='padding:10px;border:1px solid #ddd;border-radius:8px;background:#fff;'>"
            f"<b>Status</b><br>{message}"
            "</div>"
        )

    def get_next_step_guidance(self):
        return app_workflow.get_next_step_guidance(self.state)

    def workflow_view(self):
        controls = self.workflow_controls
        callbacks = self.workflow_callbacks
        context = callbacks["get_active_context"]()
        is_review_analysis = self.state["workflow_mode"] == "review_analysis"
        analysis_save_status = callbacks["get_analysis_save_status"]()
        max_step = self.get_max_unlocked_workflow_step()
        if self.state.get("current_project") and not self.has_loaded_dataset():
            max_step = max(max_step, 1)
        active_index = self.state.clamp_workflow_step(max_step)

        if not controls["results_project_name_text"].value.strip():
            controls["results_project_name_text"].value = (
                controls["recovery_project_name_text"].value.strip()
                or callbacks["suggest_new_project_name"]()
            )
        if not controls["results_mask_name_text"].value.strip():
            controls["results_mask_name_text"].value = controls["mask_name_text"].value.strip()
        if not controls["results_artifact_name_text"].value.strip():
            controls["results_artifact_name_text"].value = controls["cluster_artifact_name_text"].value.strip()

        callbacks["sync_spectral_cleanup_mode_controls"]()

        image_shape = callbacks["get_image_mask_shape"]() or (0, 0)
        try:
            total_pixel_count = int(image_shape[0]) * int(image_shape[1])
        except Exception:
            total_pixel_count = 0

        load_tab = ui_panels.build_load_tab(
            controls["source_mode"],
            controls["load_controls_out"],
            controls["load_btn"],
            excluded_wavelength_ranges_text=controls.get("excluded_wavelength_ranges_text"),
            apply_wavelength_exclusions_btn=controls.get("apply_wavelength_exclusions_btn"),
            clear_wavelength_exclusions_btn=controls.get("clear_wavelength_exclusions_btn"),
            wavelength_exclusions_status_html=controls.get("wavelength_exclusions_status_html"),
            context=context,
        )
        mask_tab = ui_panels.build_mask_tab(
            loaded=self.has_loaded_dataset(),
            mask_help=controls.get("mask_help"),
            has_mask=callbacks["has_mask"](),
            mask_needs_save=callbacks["mask_needs_save"](),
            mask_editor_active=self.state.get("active_selector") is not None,
            mask_save_status=callbacks["get_mask_save_status"](),
            active_area_label=callbacks["get_analysis_area_label"](),
            active_pixel_count=callbacks["get_active_mask_pixels"]() or 0,
            total_pixel_count=total_pixel_count,
            edit_mask_btn=controls["edit_mask_btn"],
            clear_roi_mask_btn=controls["clear_roi_mask_btn"],
            save_project_mode=controls["save_project_mode"],
            save_project_dd=controls["save_project_dd"],
            new_project_name_text=controls["new_project_name_text"],
            mask_name_text=controls["mask_name_text"],
            save_mask_btn=controls["save_mask_btn"],
            create_mask_btn=controls["create_mask_btn"],
            create_rectangle_btn=controls["create_rectangle_mask_btn"],
            create_polygon_btn=controls["create_polygon_mask_btn"],
            create_brush_btn=controls["create_brush_mask_btn"],
            mask_editor_controls_out=controls["mask_editor_controls_out"],
            project_mask_dd=controls["mask_dd"],
            load_project_mask_btn=controls["load_project_mask_btn"],
            import_group_toggle=controls["import_group_toggle"],
            import_project_dd=controls["import_project_dd"],
            import_mask_dd=controls["import_mask_dd"],
            import_mask_name_text=controls["import_mask_name_text"],
            import_mask_details_html=controls["import_mask_details_html"],
            external_import_confirm_check=controls["external_import_confirm_check"],
            align_import_mask_btn=controls["align_import_mask_btn"],
            align_left_btn=controls["align_left_btn"],
            align_right_btn=controls["align_right_btn"],
            align_reset_btn=controls["align_reset_btn"],
            align_confirm_btn=controls["align_confirm_btn"],
            align_cancel_btn=controls["align_cancel_btn"],
            alignment_status_html=controls["alignment_status_html"],
            refresh_import_projects_btn=controls["refresh_import_projects_btn"],
            preview_import_mask_btn=controls["preview_import_mask_btn"],
            import_mask_btn=controls["import_mask_btn"],
            import_project_name_text=controls["import_project_name_text"],
            save_project_for_import_btn=controls["save_project_for_import_btn"],
            active_masks_select=controls["active_masks_select"],
            activate_masks_btn=controls["activate_masks_btn"],
            clear_active_masks_btn=controls["clear_active_masks_btn"],
            active_masks_status_html=controls["active_masks_status_html"],
            save_preview_mask_btn=controls["save_preview_mask_btn"],
            save_preview_apply_btn=controls["save_preview_apply_btn"],
            save_preview_add_btn=controls["save_preview_add_btn"],
            context=context,
        )
        despiking_tab = ui_panels.build_despiking_tab(
            has_analysis_area=callbacks["has_analysis_area"](),
            despiking_help=controls["despiking_help"],
            base_summary_html=callbacks["build_prepare_base_summary_html"](),
            spike_threshold=controls["spike_threshold"],
            spike_threshold_hint=controls["spike_threshold_hint"],
            view_raw_btn=controls["view_raw_btn"],
            run_despiking_btn=controls["run_despiking_btn"],
            load_saved_spikes_btn=controls["load_saved_spikes_btn"],
            spike_stats_html=controls["spike_stats_html"],
            spectra_source_selector=controls["spectra_source_selector"],
            context=context,
        )
        clustering_tab = ui_panels.build_clustering_tab(
            has_analysis_area=callbacks["has_analysis_area"](),
            clustering_help=controls["clustering_help"],
            cluster_controls_out=controls["cluster_controls_out"],
            context=context,
        )

        cleanup_tab_active = active_index == 4
        cleanup_can_autoload = (
            controls["cleanup_mode_toggle"].value == "clusters"
            or bool(self.state.get("active_masks") or {})
        )
        if cleanup_tab_active and self.has_loaded_dataset() and cleanup_can_autoload:
            callbacks["cleanup_auto_refresh_preview"]()
        cleanup_state = self.state.get("spectral_cleanup_state") or {}
        cleanup_preview = cleanup_state.get("last_preview") or {}
        threshold_mode = controls["cleanup_threshold_mode_toggle"].value
        threshold_note_html = (
            (
                f"Remove top <b>{int(controls['cleanup_remove_percent_slider'].value)}%</b> most deviant pixels in the current working state."
                if threshold_mode == "percentile"
                else f"Remove pixels with Euclidean distance <b>&gt; {float(controls['cleanup_absolute_threshold_text'].value):.3g}</b> in the current working state."
            )
            + " Each region is cleaned separately using Euclidean distance from its own mean spectrum."
        )
        cleanup_tab = ui_panels.build_spectral_cleanup_tab(
            has_loaded_dataset=self.has_loaded_dataset(),
            cleanup_help=controls["cleanup_help"],
            input_summary_html=(
                callbacks["build_spectral_cleanup_input_summary_html"]()
                if cleanup_tab_active
                else ""
            ),
            threshold_note_html=threshold_note_html,
            preview_summary_html=(
                callbacks["build_spectral_cleanup_preview_summary_html"]()
                if cleanup_tab_active
                else ""
            ),
            cleanup_mode_toggle=controls["cleanup_mode_toggle"],
            cleanup_source_mask_dd=controls["cleanup_source_mask_dd"],
            cleanup_cluster_select=controls["cleanup_cluster_select"],
            cleanup_select_all_clusters_btn=controls["cleanup_select_all_clusters_btn"],
            cleanup_deselect_all_clusters_btn=controls["cleanup_deselect_all_clusters_btn"],
            cleanup_threshold_mode_toggle=controls["cleanup_threshold_mode_toggle"],
            cleanup_remove_percent_slider=controls["cleanup_remove_percent_slider"],
            cleanup_absolute_threshold_text=controls["cleanup_absolute_threshold_text"],
            cleanup_apply_step_btn=controls["cleanup_apply_step_btn"],
            cleanup_undo_btn=controls["cleanup_undo_btn"],
            cleanup_reset_btn=controls["cleanup_reset_btn"],
            cleanup_mask_name_text=controls["cleanup_mask_name_text"],
            cleanup_update_mask_btn=controls["cleanup_update_mask_btn"],
            cleanup_set_active_mask_btn=controls["cleanup_set_active_mask_btn"],
            cleanup_save_mask_btn=controls["cleanup_save_mask_btn"],
            cleanup_replace_subset_btn=controls["cleanup_replace_subset_btn"],
            cleanup_cluster_artifact_name_text=controls["cleanup_cluster_artifact_name_text"],
            cleanup_save_cluster_artifact_btn=controls["cleanup_save_cluster_artifact_btn"],
            cleanup_update_cluster_artifact_btn=controls["cleanup_update_cluster_artifact_btn"],
            current_mode=controls["cleanup_mode_toggle"].value,
            threshold_mode=threshold_mode,
            preview_ready=bool(cleanup_preview),
            preview_stale=callbacks["is_spectral_cleanup_preview_stale"]() if cleanup_tab_active else False,
            current_project=self.state.get("current_project"),
            current_cluster_artifact_id=self.state.get("current_cluster_artifact_id"),
            cleanup_cluster_artifact_save_status=callbacks["get_cleanup_cluster_artifact_save_status"](),
            pending_project_action_kind=(callbacks["get_pending_project_action"]() or {}).get("kind"),
            cleanup_project_name_text=controls["cleanup_project_name_text"],
            save_project_for_cleanup_btn=controls["save_project_for_cleanup_btn"],
            can_replace_active_subset=(
                controls["cleanup_mode_toggle"].value == "mask"
                and len(self.state.get("active_masks") or {}) > 1
                and controls["cleanup_source_mask_dd"].value in (self.state.get("active_masks") or {})
            ),
            context=context,
        )
        analyze_tab = ui_panels.build_analyze_tab(
            is_review_analysis=is_review_analysis,
            has_analysis_area=callbacks["has_analysis_area"](),
            analysis_help=controls["analysis_help"],
            analysis_area_mode=controls["analysis_area_mode"],
            analysis_area_controls_out=controls["analysis_area_controls_out"],
            analysis_checks=controls["analysis_checks"],
            run_selected_analyses_btn=controls["run_selected_analyses_btn"],
            analyze_run_out=controls["analyze_run_out"],
            saved_project_dd=controls["saved_project_dd"],
            saved_analysis_run_dd=controls["saved_analysis_run_dd"],
            open_saved_analysis_btn=controls["open_saved_analysis_btn"],
            saved_run_preview_out=controls["saved_run_preview_out"],
            context=context,
        )
        results_tab = ui_panels.build_results_tab(
            results_ready=self.state["results_ready"],
            is_review_analysis=is_review_analysis,
            current_analysis_saved=self.state["current_analysis_saved"],
            current_analysis_saved_meta=self.state.get("current_analysis_saved_meta"),
            current_project=self.state.get("current_project"),
            analysis_save_status=analysis_save_status,
            pending_project_action_kind=(callbacks["get_pending_project_action"]() or {}).get("kind"),
            recovery_project_name_text=controls["recovery_project_name_text"],
            save_pending_project_btn=controls["save_pending_project_btn"],
            results_project_name_text=controls["results_project_name_text"],
            results_save_project_btn=controls["results_save_project_btn"],
            results_mask_name_text=controls["results_mask_name_text"],
            results_save_mask_btn=controls["results_save_mask_btn"],
            results_artifact_name_text=controls["results_artifact_name_text"],
            results_save_artifact_btn=controls["results_save_artifact_btn"],
            results_help=controls["results_help"],
            save_analysis_run_btn=controls["save_analysis_run_btn"],
            save_analysis_as_new_btn=controls["save_analysis_as_new_btn"],
            download_report_btn=controls["download_report_btn"],
            open_output_folder_btn=controls["open_output_folder_btn"],
            results_action_out=controls["results_action_out"],
            results_out=controls["results_out"],
            saved_project_dd=controls["saved_project_dd"],
            saved_analysis_run_dd=controls["saved_analysis_run_dd"],
            open_saved_analysis_btn=controls["open_saved_analysis_btn"],
            saved_run_preview_out=controls["saved_run_preview_out"],
            context=context,
        )
        panels = [load_tab, mask_tab, despiking_tab, clustering_tab, cleanup_tab, analyze_tab, results_tab]
        return panels[active_index]

    def update_navigation(self) -> None:
        if self.state["entry_mode"] != "workflow":
            self.workflow_nav_html.layout.display = "none"
            self.next_step_button.layout.display = "none"
            self.workflow_rail_html.value = ui_presenters.build_workflow_review_html()
            self.render_top_ribbon()
            self.render_right_inspector()
            return

        self.workflow_nav_html.layout.display = ""
        self.next_step_button.layout.display = ""
        current_label, can_advance, helper_text = self.get_next_step_guidance()
        current_step = min(self.state["workflow_tab_index"], 6)
        next_button_state = ui_presenters.get_next_step_button_state(current_step, can_advance)
        self.next_step_button.description = next_button_state["description"]
        self.next_step_button.disabled = bool(next_button_state["disabled"])
        self.workflow_nav_html.value = ui_presenters.build_workflow_nav_html(current_label, helper_text)
        max_step = self.get_max_unlocked_workflow_step()
        self.workflow_rail_html.value = ui_presenters.build_workflow_rail_html(current_step, max_step)
        self.render_top_ribbon()
        self.render_right_inspector()

    def render_entry_content(self, *args) -> None:
        self.state.enter_workflow_entry()
        with self.entry_content_output:
            clear_output(wait=True)
            display(self.workflow_view())
        self.render_analysis_step_summary()
        self.render_results_view()
        self.update_navigation()
        self.render_right_inspector()

    def go_to_next_step(self, _=None) -> None:
        if self.state["entry_mode"] != "workflow":
            return
        current_step = min(self.state["workflow_tab_index"], 6)
        _, can_advance, helper_text = self.get_next_step_guidance()
        if current_step >= 6 or not can_advance:
            self.set_status(helper_text)
            self.update_navigation()
            return
        opened_step = self.state.open_workflow_step(
            min(current_step + 1, self.get_max_unlocked_workflow_step()),
            self.workflow_labels,
        )
        self.render_entry_content()
        self.set_status(f"Opened {self.workflow_labels[opened_step]} tools.")

    def refresh_visible_ui(self) -> None:
        self.render_mask_save_controls()
        self.render_cluster_controls()
        self.render_analysis_area_controls()
        self.render_entry_content()
        self.update_navigation()

    def render_load_controls(self, *args) -> None:
        controls = self.workflow_controls
        self.state["source_mode"] = controls["source_mode"].value
        ui_panels.render_load_controls(
            output=controls["load_controls_out"],
            source_mode=controls["source_mode"],
            raw_path_text=controls["raw_path_text"],
            browser_dir_text=controls["browser_dir_text"],
            refresh_folders_btn=controls["refresh_folders_btn"],
            raw_folder_select=controls["folder_dd"],
            go_up_btn=controls["go_up_btn"],
            go_into_btn=controls["go_into_btn"],
            use_folder_btn=controls["use_raw_btn"],
            load_btn=controls["load_btn"],
            project_dd=controls["project_dd"],
            mask_dd=controls["mask_dd"],
        )

    def render_mask_save_controls(self, *args) -> None:
        controls = self.workflow_controls
        controls["save_project_mode"].layout.display = "none"
        controls["save_project_dd"].layout.display = "none"
        if self.state.get("current_project"):
            controls["new_project_name_text"].layout.display = "none"
            controls["new_project_name_text"].description = "Project:"
            controls["new_project_name_text"].placeholder = "Current project"
            if controls["new_project_name_text"].value.strip() == "":
                controls["new_project_name_text"].value = self.state["current_project"]
        else:
            controls["new_project_name_text"].layout.display = ""
            controls["new_project_name_text"].description = "Project:"
            controls["new_project_name_text"].placeholder = "New project name"
        controls["save_mask_btn"].description = "Save mask"

    def saved_runs_view(self):
        controls = self.workflow_controls
        return ui_panels.build_saved_runs_view(
            saved_runs_info_html=controls["saved_runs_info_html"],
            saved_project_dd=controls["saved_project_dd"],
            saved_analysis_run_dd=controls["saved_analysis_run_dd"],
            open_saved_analysis_btn=controls["open_saved_analysis_btn"],
            saved_run_preview_out=controls["saved_run_preview_out"],
            context=self.workflow_callbacks["get_active_context"](),
        )

    def render_cluster_controls(self, *args) -> None:
        controls = self.workflow_controls
        callbacks = self.workflow_callbacks
        if callbacks["has_cluster_state"]():
            callbacks["refresh_cluster_means_from_state"]()
        cluster_state = callbacks["get_cluster_state"]()
        active_ids = callbacks["get_active_cluster_ids"](cluster_state)
        visible_ids = callbacks["get_visible_cluster_ids"](cluster_state)
        callbacks["update_cluster_name_apply_button"]()
        ui_panels.render_cluster_controls(
            output=controls["cluster_controls_out"],
            has_loaded_dataset=self.has_loaded_dataset(),
            has_analysis_area=callbacks["has_analysis_area"](),
            base_preparation_mask=callbacks["get_base_preparation_mask"](),
            has_cluster_state=callbacks["has_cluster_state"](),
            cluster_state=cluster_state,
            active_cluster_ids=active_ids,
            working_cluster_ids=callbacks["get_working_cluster_ids"](cluster_state),
            visible_cluster_ids=visible_ids,
            cluster_counts=self.state.get("cluster_counts_by_id") or callbacks["get_cluster_counts_by_id"](cluster_state),
            suggested_main_cluster=(self.state.get("cluster_metadata") or {}).get("suggested_main_cluster"),
            operation_history=callbacks["get_cluster_operation_history"](cluster_state),
            cluster_display_name=callbacks["get_cluster_display_name"],
            cluster_color=callbacks["get_cluster_color"],
            cluster_colors=callbacks["get_cluster_colors"],
            pending_cluster_selection=self.state.get("pending_cluster_selection"),
            on_pending_clusters_change=callbacks["update_pending_cluster_selection"],
            apply_cluster_selection_btn=controls["apply_cluster_selection_btn"],
            pending_cluster_name_edits=self.state.get("pending_cluster_name_edits"),
            on_pending_cluster_name_change=callbacks["update_pending_cluster_name"],
            apply_cluster_name_changes_btn=controls["apply_cluster_name_changes_btn"],
            false_rgb=self.state.get("false_rgb"),
            roi_mask=self.state.get("roi_mask"),
            cluster_label_map=self.state.get("cluster_label_map"),
            cluster_mean_spectra=self.state.get("cluster_mean_spectra"),
            cluster_mode_spectra=self.state.get("cluster_mode_spectra"),
            waves=self.state.get("waves"),
            excluded_wavelength_ranges=self.state.get("excluded_wavelength_ranges"),
            spectrum_display_mode=self.state.get("spectrum_display_mode"),
            figure_size_for_image=callbacks["get_ui_figure_size"],
            plot_cluster_overlay_figure=plot_cluster_overlay_figure,
            plot_cluster_mean_spectra_figure=plot_cluster_mean_spectra_figure,
            on_render_cluster_figures=lambda title, figures: None,
            render_outputs=False,
            cluster_count_slider=controls["cluster_count_slider"],
            cluster_method_dropdown=controls.get("cluster_method_dropdown"),
            cluster_method_help_html=controls.get("cluster_method_help_html"),
            cluster_normalize_checkbox=controls["cluster_normalize_checkbox"],
            cluster_view_toggle=controls["cluster_view_toggle"],
            cluster_show_mean_checkbox=controls["cluster_show_mean_checkbox"],
            cluster_show_mode_checkbox=controls["cluster_show_mode_checkbox"],
            cluster_overlay_alpha_slider=controls["cluster_overlay_alpha_slider"],
            cluster_roi_btn=controls["cluster_roi_btn"],
            merge_selected_clusters_btn=controls["merge_selected_clusters_btn"],
            recluster_subset_btn=controls["recluster_subset_btn"],
            discard_clusters_btn=controls["discard_clusters_btn"],
            reset_working_subset_btn=controls["reset_working_subset_btn"],
            reset_clustering_btn=controls["reset_clustering_btn"],
            derived_mask_name_text=controls["derived_mask_name_text"],
            set_selection_as_active_mask_btn=controls["set_selection_as_active_mask_btn"],
            replace_selection_subset_btn=controls["replace_selection_subset_btn"],
            selection_replace_mask_dd=controls["selection_replace_mask_dd"],
            update_prepared_mask_btn=controls["update_prepared_mask_btn"],
            save_prepared_mask_btn=controls["save_prepared_mask_btn"],
            saved_cluster_artifact_dd=controls["saved_cluster_artifact_dd"],
            cluster_artifact_name_text=controls["cluster_artifact_name_text"],
            load_saved_clustering_btn=controls["load_saved_clustering_btn"],
            save_clustering_snapshot_btn=controls["save_clustering_snapshot_btn"],
            update_clustering_snapshot_btn=controls["update_clustering_snapshot_btn"],
            current_project=self.state.get("current_project"),
            current_mask_name=self.state.get("current_mask_name"),
            current_cluster_artifact_id=self.state.get("current_cluster_artifact_id"),
            cluster_dirty=bool(self.state.get("cluster_dirty")),
            pending_project_action_kind=(self.state.get("pending_project_action") or {}).get("kind"),
            cluster_project_name_text=controls["cluster_project_name_text"],
            save_project_for_cluster_btn=controls["save_project_for_cluster_btn"],
            can_replace_active_subset=(
                len(self.state.get("active_masks") or {}) > 1
                and bool(getattr(controls["selection_replace_mask_dd"], "options", []))
            ),
        )
        callbacks["render_cluster_output_figures"]()

    def render_analysis_area_controls(self, *args) -> None:
        controls = self.workflow_controls
        callbacks = self.workflow_callbacks
        if controls["analysis_area_mode"].value == "selected_clusters":
            selected_ids = callbacks["get_analysis_cluster_ids"]()
            if not self.has_loaded_dataset():
                controls["cluster_regions_html"].value = "<i>Load a dataset to enable clustering-based analysis regions.</i>"
            elif not callbacks["has_cluster_state"]():
                controls["cluster_regions_html"].value = (
                    "<i>No active clustering artifact is loaded. Run clustering or load a saved cluster artifact first.</i>"
                )
            elif not selected_ids:
                controls["cluster_regions_html"].value = (
                    "<i>No clusters are analysis-selected. Check one or more clusters in Clustering to use them as separate analysis regions.</i>"
                )
            else:
                scope = callbacks["get_current_cluster_scope"]() or {"source_scope": "whole_image", "source_name": None}
                artifact_id = self.state.get("current_cluster_artifact_id") or "unsaved in-memory clustering"
                items = []
                for cluster_id in selected_ids:
                    color = callbacks["get_cluster_color"](cluster_id) or "#888888"
                    pixel_count = int(self.state.get("cluster_counts_by_id", {}).get(int(cluster_id), 0))
                    items.append(
                        "<li>"
                        f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:{color};margin-right:6px;'></span>"
                        f"{callbacks['get_cluster_display_name'](cluster_id)} (id {int(cluster_id)}, {pixel_count} px)"
                        "</li>"
                    )
                source_label = (
                    "Whole image"
                    if scope.get("source_scope") == "whole_image"
                    else (scope.get("source_name") or "Active mask")
                )
                controls["cluster_regions_html"].value = (
                    "<div style='padding:6px 0;'>"
                    "<b>Active clustering artifact</b><br>"
                    f"Source: {source_label}<br>"
                    f"Artifact: {artifact_id}<br>"
                    f"Selected regions: {len(selected_ids)}<br>"
                    "<span style='font-size:12px;color:#555;'>"
                    "Each selected cluster becomes one analysis region. These regions are used for computation only and are not saved as masks unless you explicitly do that in Clustering."
                    "</span>"
                    f"<ul style='margin:8px 0 0 18px;padding:0;'>{''.join(items)}</ul>"
                    "</div>"
                )
        ui_panels.render_analysis_area_controls(
            output=controls["analysis_area_controls_out"],
            analysis_area_mode=controls["analysis_area_mode"],
            analysis_orientation=controls["analysis_orientation"],
            regions_slider=controls["regions_slider"],
            cluster_regions_html=controls["cluster_regions_html"],
        )

    def render_top_ribbon(self) -> None:
        with self.top_ribbon_output:
            clear_output(wait=True)
            display(ui_layout.build_top_ribbon(
                selected_tool=self.get_selected_tool_id(),
                selected_primary_tab=self.state["primary_tab"],
                disabled_tools=self.get_disabled_tools(),
                inspector_open=self.state["inspector_open"],
                inspector_pinned=self.state["inspector_pinned"],
                on_primary_tab_selected=self.select_primary_tab,
                on_tool_selected=self.select_tool_context,
                on_inspector_toggled=self.toggle_inspector,
                on_inspector_pin_toggled=self.toggle_inspector_pin,
                project_name=self.state.get("current_project"),
                project_unsaved=self.state.get("current_project") in (None, ""),
                on_save_project=self.on_save_project,
            ))

    def render_right_inspector(self) -> None:
        selected_label = ui_presenters.get_inspector_title(self.state["workflow_tab_index"])
        self.close_inspector_button.description = "Close"
        self.close_inspector_button.icon = "times"
        self.pin_inspector_button.description = "Pinned" if self.state["inspector_pinned"] else "Pin"
        self.pin_inspector_button.icon = "thumb-tack"
        self.pin_inspector_button.button_style = "primary" if self.state["inspector_pinned"] else ""
        with self.right_inspector_output:
            clear_output(wait=True)
            display(ui_layout.build_right_inspector(
                title="Masks" if self.state["workflow_tab_index"] == 1 else selected_label,
                mode_section=self.mode_section,
                navigation_section=self.navigation_section,
                entry_content_out=self.entry_content_output,
                close_button=self.close_inspector_button,
                pin_button=self.pin_inspector_button,
                visible=self.state["inspector_open"],
                pinned=self.state["inspector_pinned"],
                compact_header=self.state["workflow_tab_index"] == 1,
            ))

    def update_contents_toggle_label(self, *args) -> None:
        toggle_state = ui_presenters.get_contents_toggle_state(self.contents_toggle.value)
        self.contents_toggle.description = toggle_state["description"]
        self.contents_toggle.icon = toggle_state["icon"]

    def render_left_sidebar(self) -> None:
        with self.left_sidebar_output:
            clear_output(wait=True)
            display(ui_layout.build_left_sidebar(
                object_tree=self.object_tree_output,
                active_context_summary=self.active_context_output,
                contents_visible=self.contents_toggle.value,
            ))

    def reset_tool_view(self, previous_tool_id=None, next_tool_id=None) -> None:
        """Clear transient displays when switching top-bar tools."""
        self.disconnect_active_selector()
        self.clear_tool_output()
        self.close_workspace_figure()
        self.close_all_figures()
        self.state.clear_tool_view_state()

        for output_widget in self.transient_output_widgets:
            with output_widget:
                clear_output(wait=True)

        tool_label_map = {
            "data": ("Data workspace", "Load a dataset or open a project to start rendering imagery here.", "data"),
            "mask": ("Mask workspace", "Mask creation and editing views will appear here when you launch a mask action.", "mask"),
            "despiking": ("Despiking workspace", "Run a despiking action to render spectra and correction outputs here.", "despiking"),
            "clustering": ("Clustering", "Cluster map and spectra appear here automatically.", "clustering"),
            "spectral_cleanup": ("Spectral Cleanup", "Deviation map appears automatically for the selected cleanup mask.", "cleanup"),
            "analysis": ("Analysis workspace", "Configure the analysis area and choose which analyses to run. Completed runs open automatically in Results.", "analysis"),
            "results": ("Results workspace", "Current or saved analysis outputs appear here automatically after a successful run.", "results"),
        }
        title, subtitle, badge = tool_label_map.get(
            next_tool_id,
            ("Image workspace", "Tool view reset. Select a tool action to render fresh output.", "canvas"),
        )
        self.set_workspace_header(title, subtitle, badge)
        if next_tool_id in {"spectral_cleanup", "clustering"}:
            self.main_view_output.layout.display = "none"
            return
        self.main_view_output.layout.display = ""
        with self.main_view_output:
            clear_output(wait=True)
            display(widgets.HTML(
                "<div style='padding:28px;border:1px solid #d6e2df;background:#fbfcfd;'>"
                f"<div style='font-size:18px;font-weight:900;color:#172f2a;margin-bottom:8px;'>{title}</div>"
                f"<div style='font-size:13px;color:#465a61;line-height:1.5;max-width:760px;'>{subtitle}</div>"
                "</div>"
            ))

    def open_results_view(self) -> None:
        self.state.open_results_step()
        self.refresh_visible_ui()

    def select_tool_context(self, tool_id: str) -> None:
        if tool_id not in self.tool_to_step:
            return
        previous_tool_id = self.get_selected_tool_id()
        self.state.enter_workflow_entry()
        target_step = self.tool_to_step[tool_id]
        max_step = self.get_max_unlocked_workflow_step()
        if self.state.get("current_project") and not self.has_loaded_dataset():
            max_step = max(max_step, 1)
        if target_step > max_step:
            opened_step = self.state.open_workflow_step(max_step, self.workflow_labels)
            self.reset_tool_view(previous_tool_id=previous_tool_id, next_tool_id=tool_id)
            self.render_entry_content()
            self.set_status(f"That tool is not available yet. Opening {self.workflow_labels[opened_step]} instead.")
            return
        opened_step = self.state.open_workflow_step(target_step, self.workflow_labels)
        self.reset_tool_view(previous_tool_id=previous_tool_id, next_tool_id=tool_id)
        self.render_entry_content()
        if tool_id == "mask" and self.state.get("active_selector") is None and self.state.get("false_rgb") is not None:
            self.redraw_current_view("Mask workspace")
        review_note = " Saved analysis remains read-only." if self.state["workflow_mode"] == "review_analysis" else ""
        self.set_status(f"Opened {self.workflow_labels[opened_step]} tools.{review_note}")

    def select_primary_tab(self, tab_label: str) -> None:
        self.state.select_primary_tab(tab_label)
        if tab_label in self.workflow_tab_to_tool:
            self.select_tool_context(self.workflow_tab_to_tool[tab_label])
            return
        if tab_label in {"Home", "View", "Help"} and self.state.hide_inspector_unless_pinned():
            self.clear_tool_output()
        self.render_top_ribbon()
        self.render_right_inspector()

    def toggle_inspector(self) -> None:
        self.state.toggle_inspector()
        self.render_top_ribbon()
        self.render_right_inspector()

    def toggle_inspector_pin(self) -> None:
        self.state.toggle_inspector_pin()
        self.render_top_ribbon()
        self.render_right_inspector()

    def close_inspector(self, _=None) -> None:
        self.state.close_inspector()
        self.render_top_ribbon()
        self.render_right_inspector()
