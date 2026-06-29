"""Results-stage controller callbacks."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import ipywidgets as widgets
from IPython.display import HTML, clear_output, display

import app.results_workflow as app_results_workflow
from storage.analysis_store import ensure_analysis_report, save_analysis_run_to_project
from storage.project_paths import get_new_york_timestamp
import ui.panels as ui_panels
import ui.presenters as ui_presenters


class ResultsController:
    """Own save/export actions for the Results workflow stage."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        reporting,
        save_button,
        save_as_new_button,
        download_button,
        results_action_output,
        analysis_output,
        results_output,
        button_loading: Callable[[Any, str], AbstractContextManager],
        recovery_project_name_text,
        set_status: Callable[[str], None],
        queue_project_recovery: Callable[..., None],
        get_analysis_save_status: Callable[[], dict[str, Any]],
        get_analysis_storage_name: Callable[[], str | None],
        get_active_mask: Callable[[], Any],
        get_active_context: Callable[[], Any],
        get_analysis_area_label: Callable[[], str],
        get_selected_tool_id: Callable[[], str],
        display_tool_figures: Callable[..., None],
        refresh_saved_analysis_runs: Callable[[], None],
        refresh_visible_ui: Callable[[], None],
        clear_pending_project_action: Callable[[], None],
        set_pending_project_action: Callable[..., None] | None = None,
        save_project_and_resume: Callable[..., None] | None = None,
        save_mask: Callable[..., None] | None = None,
        save_cluster_artifact: Callable[..., None] | None = None,
        results_project_name_text=None,
        results_mask_name_text=None,
        results_artifact_name_text=None,
        mask_name_text=None,
        cluster_artifact_name_text=None,
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.reporting = reporting
        self.save_button = save_button
        self.save_as_new_button = save_as_new_button
        self.download_button = download_button
        self.results_action_output = results_action_output
        self.analysis_output = analysis_output
        self.results_output = results_output
        self.button_loading = button_loading
        self.recovery_project_name_text = recovery_project_name_text
        self.set_status = set_status
        self.queue_project_recovery = queue_project_recovery
        self.get_analysis_save_status = get_analysis_save_status
        self.get_analysis_storage_name = get_analysis_storage_name
        self.get_active_mask = get_active_mask
        self.get_active_context = get_active_context
        self.get_analysis_area_label = get_analysis_area_label
        self.get_selected_tool_id = get_selected_tool_id
        self.display_tool_figures = display_tool_figures
        self.refresh_saved_analysis_runs = refresh_saved_analysis_runs
        self.refresh_visible_ui = refresh_visible_ui
        self.clear_pending_project_action = clear_pending_project_action
        self.set_pending_project_action = set_pending_project_action
        self.save_project_and_resume = save_project_and_resume
        self.save_mask = save_mask
        self.save_cluster_artifact = save_cluster_artifact
        self.results_project_name_text = results_project_name_text
        self.results_mask_name_text = results_mask_name_text
        self.results_artifact_name_text = results_artifact_name_text
        self.mask_name_text = mask_name_text
        self.cluster_artifact_name_text = cluster_artifact_name_text

    def clear_action_feedback(self) -> None:
        with self.results_action_output:
            clear_output(wait=True)

    def show_feedback(self, message, file_path=None, auto_download=False) -> None:
        with self.results_action_output:
            clear_output(wait=True)
            display(widgets.HTML(ui_presenters.build_results_action_html(message, file_path=file_path)))
            if auto_download and file_path is not None and os.path.exists(file_path):
                try:
                    payload = ui_presenters.build_auto_download_payload(file_path)
                    if payload is not None:
                        display(HTML(payload["script"]))
                except Exception:
                    display(widgets.HTML(
                        "<i>Direct browser download is not supported in this environment. The file was still saved normally.</i>"
                    ))

    def show_error(self, message) -> None:
        with self.results_action_output:
            clear_output(wait=True)
            display(widgets.HTML(ui_presenters.build_results_action_unavailable_html(message)))

    def show_analysis_message(self, message, is_error=False) -> None:
        border = "#d9b3b3" if is_error else "#bfd9bf"
        background = "#fff1f1" if is_error else "#f3fbf3"
        title = "Analysis not completed" if is_error else "Analysis update"
        with self.analysis_output:
            clear_output(wait=True)
            display(widgets.HTML(
                f"<div style='padding:10px;border:1px solid {border};border-radius:8px;background:{background};'>"
                f"<b>{title}</b><br>{message}"
                "</div>"
            ))

    def render_analysis_step_summary(self) -> None:
        with self.analysis_output:
            clear_output(wait=True)
            if not self.state["results_ready"] or self.state["current_analysis_context"] is None:
                display(widgets.HTML(ui_presenters.build_no_analysis_run_html()))
                return

            context = self.state["current_analysis_context"]
            display(widgets.HTML(ui_presenters.build_analysis_step_summary_html(
                context=context,
                analysis_area_label=self.get_analysis_area_label(),
                current_analysis_saved=self.state["current_analysis_saved"],
                current_analysis_saved_dir=self.state["current_analysis_saved_dir"],
                current_analysis_report_path=self.state.get("current_analysis_report_path"),
                workflow_mode=self.state["workflow_mode"],
            )))

    def render_results_view(self) -> None:
        def render_result_figures(title, figures):
            if self.get_selected_tool_id() == "results":
                self.display_tool_figures(title, figures, owner="results")

        ui_panels.render_results_view(
            output=self.results_output,
            context=self.get_active_context(),
            analysis_result=self.state["current_analysis_result"],
            analysis_context=self.state["current_analysis_context"] or {},
            active_mask=self.get_active_mask(),
            false_rgb=self.state.get("false_rgb"),
            spike_df=self.state.get("spike_outlier_df"),
            correction_df=self.state.get("correction_df"),
            cube_data=self.state.get("cube_data"),
            corrected_cube_data=self.state.get("corrected_cube_data"),
            waves=self.state.get("waves"),
            spectra_mode=self.state.get("spectra_mode"),
            analysis_area_label=self.get_analysis_area_label(),
            on_render_result_figures=render_result_figures,
            render_outputs=self.get_selected_tool_id() == "results",
        )

    def _build_saved_run_metadata(self, save_result: dict[str, Any], mask_name: str | None) -> dict[str, Any]:
        # Keep one compact saved-run record so the UI can switch from "save" to "saved" actions.
        return app_results_workflow.build_saved_run_metadata(self.state, save_result, mask_name)

    def _apply_saved_run_state(self, save_result: dict[str, Any], *, mask_name: str | None) -> dict[str, Any]:
        saved_meta = app_results_workflow.apply_saved_run_state(
            self.state,
            save_result,
            mask_name=mask_name,
        )
        self.clear_pending_project_action()
        self.refresh_saved_analysis_runs()
        self.refresh_visible_ui()
        self.save_button.disabled = True
        self.save_button.description = "Analysis saved"
        return saved_meta

    def _show_saved_success(self, saved_meta: dict[str, Any], *, duplicate: bool = False) -> None:
        action_label = "Analysis saved successfully" if not duplicate else "Analysis saved as a new run"
        # The persistent Results panel already shows the saved-run summary.
        # Keep the action area for downloads, folder opens, and error states only.
        self.set_status(f"{action_label}. Run: {saved_meta.get('run_id')}")

    def _show_already_saved(self) -> None:
        saved_meta = dict(self.state.get("current_analysis_saved_meta") or {})
        run_id = saved_meta.get("run_id") or self.state.get("current_analysis_run_id") or "n/a"
        self.set_status(f"This analysis is already saved as run '{run_id}'.")

    def _resolve_run_id(self, *, save_as_new: bool) -> str | None:
        if save_as_new:
            return get_new_york_timestamp()
        return self.state.get("current_analysis_run_id")

    def _save_analysis_run_to_project(self, *, save_as_new: bool, mask_name: str) -> dict[str, Any]:
        analysis_context = dict(self.state["current_analysis_context"])
        run_id = self._resolve_run_id(save_as_new=save_as_new)
        analysis_context["run_id"] = run_id
        report_ready_result = self.state.get("current_analysis_result") or self.state.get("current_analysis_results")
        save_result = save_analysis_run_to_project(
            project_root=self.project_root,
            project_name=self.state["current_project"],
            mask_name=mask_name,
            analysis_result=report_ready_result,
            analysis_context=analysis_context,
            run_id=run_id,
            spike_outlier_df=self.state.get("spike_outlier_df"),
            correction_df=self.state.get("correction_df"),
            robust_z=self.state.get("robust_z"),
            spike_params=self.state["current_analysis_result"].get("spike_info", {}).get("parameters"),
            spike_figure_context={
                "waves": self.state.get("waves"),
                "cube_original": self.state.get("cube_data"),
                "cube_corrected": self.state.get("corrected_cube_data"),
                "false_rgb": self.state.get("false_rgb"),
                "analysis_mask": self.get_active_mask(),
            },
        )
        if "saved_at" not in save_result:
            save_result["saved_at"] = analysis_context.get("saved_at") or get_new_york_timestamp()
        return save_result

    def _ensure_report_path(self) -> str:
        run_dir = self.state.get("current_analysis_saved_dir")
        run_id = self.state.get("current_analysis_run_id")
        project_name = self.state.get("current_project")
        report_path = self.state.get("current_analysis_report_path")
        if run_dir is None or run_id is None or project_name in (None, ""):
            raise ValueError("No saved analysis run is available for report generation.")
        if report_path and os.path.exists(report_path):
            return report_path
        regenerated = ensure_analysis_report(
            project_root=self.project_root,
            project_name=project_name,
            run_id=run_id,
            analysis_result=self.state.get("current_analysis_result") or self.state.get("current_analysis_results"),
            analysis_context=self.state.get("current_analysis_context") or {},
            mask_name=(self.state.get("current_analysis_context") or {}).get("mask_name"),
            workflow_mode=self.state.get("workflow_mode", "new"),
            saved_run_dir=run_dir,
            spike_outlier_df=self.state.get("spike_outlier_df"),
            correction_df=self.state.get("correction_df"),
            waves=self.state.get("waves"),
            cube_original=self.state.get("cube_data"),
            cube_corrected=self.state.get("corrected_cube_data"),
        )
        app_results_workflow.apply_report_path(self.state, regenerated)
        return regenerated

    def save_analysis_run(self, _=None) -> None:
        self._save_analysis_run(save_as_new=False, loading_text="Saving analysis...")

    def save_analysis_as_new_run(self, _=None) -> None:
        self._save_analysis_run(save_as_new=True, loading_text="Saving new run...")

    def _save_analysis_run(self, *, save_as_new: bool, loading_text: str) -> None:
        button = self.save_as_new_button if save_as_new else self.save_button
        with self.button_loading(button, loading_text) as active:
            if not active:
                return
            if self.state["workflow_mode"] == "review_analysis":
                message = "Reviewing a saved analysis run. Saving a new analysis run is disabled in review mode."
                self.show_error(message)
                self.set_status(message)
                return
            if self.state["current_analysis_result"] is None or self.state["current_analysis_context"] is None:
                message = "Run analyses in the Analysis tool before saving an analysis run."
                self.show_error(message)
                self.set_status(message)
                return
            if self.state["current_analysis_saved"] and self.state["current_analysis_saved_dir"] and not save_as_new:
                self._show_already_saved()
                return
            save_status = self.get_analysis_save_status()
            if save_status.get("required_action") == "save_project":
                self.queue_project_recovery(
                    "save_analysis_run",
                    "results",
                    project_name_widget=self.recovery_project_name_text,
                    status_message=(
                        "This analysis run belongs to an unsaved session. "
                        "Save the project first, then we'll continue 'Save analysis run'."
                    ),
                )
                return
            if not save_status.get("can_save_analysis_run"):
                message = save_status.get("message") or "The current analysis area must be stabilized before saving."
                self.show_error(message)
                self.set_status(message)
                self.refresh_visible_ui()
                return
            mask_name = self.get_analysis_storage_name()
            try:
                save_result = self._save_analysis_run_to_project(save_as_new=save_as_new, mask_name=mask_name)
            except Exception as e:
                message = f"Save analysis run failed: {type(e).__name__}: {e}"
                self.show_error(message)
                self.set_status(message)
                return
            saved_meta = self._apply_saved_run_state(save_result, mask_name=mask_name)
            self._show_saved_success(saved_meta, duplicate=save_as_new)

    def download_report(self, _=None) -> None:
        with self.button_loading(self.download_button, "Preparing report...") as active:
            if not active:
                return
            if self.state["current_analysis_saved_dir"] is None:
                message = "Save the current analysis run or open a saved analysis before downloading the PDF report."
                self.show_error(message)
                self.set_status(message)
                return
            try:
                report_path = self._ensure_report_path()
            except Exception as e:
                message = f"Download PDF report failed: {type(e).__name__}: {e}"
                self.show_error(message)
                self.set_status(message)
                return
            app_results_workflow.apply_report_download_state(self.state, report_path)
            self.show_feedback(
                "<b>Download PDF report</b><br>Using saved report:",
                file_path=report_path,
                auto_download=True,
            )
            self.set_status(f"PDF report ready: {report_path}")

    def open_output_folder(self, _=None) -> None:
        target = self.state["current_analysis_saved_dir"]
        if target is None:
            message = "No saved analysis folder is available to open yet."
            self.show_error(message)
            self.set_status(message)
            return
        opened, folder = self.reporting.try_open_folder(target)
        if opened:
            self.show_feedback("<b>Opened containing folder</b>", file_path=folder)
            self.set_status(f"Opened containing folder: {folder}")
        else:
            self.show_feedback(
                "<b>Open containing folder is not supported in this environment.</b><br>Use this path:",
                file_path=folder,
            )
            self.set_status(f"Containing folder path: {folder}")

    def save_project_from_results(self, _=None) -> None:
        if self.set_pending_project_action is None or self.save_project_and_resume is None:
            self.set_status("Project save recovery is not available from Results.")
            return
        app_results_workflow.prepare_results_project_save(
            set_pending_project_action=self.set_pending_project_action,
            recovery_project_name_text=self.recovery_project_name_text,
            results_project_name=getattr(self.results_project_name_text, "value", ""),
        )
        self.save_project_and_resume()

    def save_mask_from_results(self, _=None) -> None:
        if self.save_mask is None or self.mask_name_text is None:
            self.set_status("Mask saving is not available from Results.")
            return
        app_results_workflow.prepare_results_mask_save(
            mask_name_text=self.mask_name_text,
            results_mask_name=getattr(self.results_mask_name_text, "value", ""),
        )
        self.save_mask()

    def save_cluster_artifact_from_results(self, _=None) -> None:
        if (
            self.set_pending_project_action is None
            or self.save_cluster_artifact is None
            or self.cluster_artifact_name_text is None
        ):
            self.set_status("Cluster artifact saving is not available from Results.")
            return
        app_results_workflow.prepare_results_cluster_artifact_save(
            set_pending_project_action=self.set_pending_project_action,
            cluster_artifact_name_text=self.cluster_artifact_name_text,
            results_artifact_name=getattr(self.results_artifact_name_text, "value", ""),
        )
        self.save_cluster_artifact()
