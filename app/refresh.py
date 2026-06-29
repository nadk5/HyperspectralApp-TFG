"""UI refresh and selector synchronization helpers."""

from __future__ import annotations

import os
from typing import Callable

from storage.analysis_store import list_saved_analysis_runs
from storage.cluster_store import list_cluster_artifacts
from storage.mask_store import list_masks, list_projects


class RefreshManager:
    """Coordinate dropdown refreshes from authoritative app/storage state."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        project_dd,
        save_project_dd,
        saved_project_dd,
        mask_dd,
        saved_cluster_artifact_dd,
        saved_analysis_run_dd,
        browser_dir_text,
        folder_dd,
        raw_path_text,
        render_object_tree: Callable[[], None],
        get_current_cluster_scope: Callable[[], dict[str, str | None] | None],
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.project_dd = project_dd
        self.save_project_dd = save_project_dd
        self.saved_project_dd = saved_project_dd
        self.mask_dd = mask_dd
        self.saved_cluster_artifact_dd = saved_cluster_artifact_dd
        self.saved_analysis_run_dd = saved_analysis_run_dd
        self.browser_dir_text = browser_dir_text
        self.folder_dd = folder_dd
        self.raw_path_text = raw_path_text
        self.render_object_tree = render_object_tree
        self.get_current_cluster_scope = get_current_cluster_scope

    def sync_project_dropdowns(self, project_name: str | None = None) -> None:
        project_name = project_name or self.state.get("current_project")
        if not project_name:
            return
        for dropdown in (self.project_dd, self.save_project_dd, self.saved_project_dd):
            options = list(getattr(dropdown, "options", []) or [])
            normalized = [opt[1] if isinstance(opt, tuple) and len(opt) >= 2 else opt for opt in options]
            if project_name in normalized:
                dropdown.value = project_name

    def select_project_mask(self, mask_name: str | None) -> None:
        if not mask_name:
            return
        options = list(getattr(self.mask_dd, "options", []) or [])
        normalized = [opt[1] if isinstance(opt, tuple) and len(opt) >= 2 else opt for opt in options]
        if mask_name in normalized:
            self.mask_dd.value = mask_name

    def sync_saved_artifact_selection(
        self,
        *,
        project_name: str | None = None,
        mask_name: str | None = None,
        artifact_id: str | None = None,
    ) -> None:
        self.sync_project_dropdowns(project_name=project_name)
        if mask_name is not None:
            self.select_project_mask(mask_name)
        if artifact_id is not None:
            options = list(getattr(self.saved_cluster_artifact_dd, "options", []) or [])
            normalized = [opt[1] if isinstance(opt, tuple) and len(opt) >= 2 else opt for opt in options]
            if artifact_id in normalized:
                self.saved_cluster_artifact_dd.value = artifact_id

    def refresh_projects(self, *_args) -> None:
        projects = list_projects(self.project_root)
        self.project_dd.options = projects
        self.save_project_dd.options = projects
        self.saved_project_dd.options = projects
        preferred_project = self.state.get("current_project")
        if projects:
            if preferred_project in projects:
                self.project_dd.value = preferred_project
                self.save_project_dd.value = preferred_project
                self.saved_project_dd.value = preferred_project
            else:
                if self.project_dd.value not in projects:
                    self.project_dd.value = projects[0]
                if self.save_project_dd.value not in projects:
                    self.save_project_dd.value = projects[0]
                if self.saved_project_dd.value not in projects:
                    self.saved_project_dd.value = projects[0]
        self.refresh_saved_analysis_runs()

    def refresh_masks(self, *_args) -> None:
        project_name = self.state.get("current_project") or self.project_dd.value
        if not project_name:
            self.mask_dd.options = []
            self.refresh_cluster_artifacts()
            self.render_object_tree()
            return
        mask_names = list_masks(self.project_root, project_name)
        self.mask_dd.options = mask_names
        preferred_mask = self.state.get("current_mask_name")
        if mask_names:
            if preferred_mask in mask_names:
                self.mask_dd.value = preferred_mask
            elif self.mask_dd.value not in mask_names:
                self.mask_dd.value = mask_names[0]
        self.refresh_cluster_artifacts()
        self.render_object_tree()

    def refresh_cluster_artifacts(self, *_args) -> None:
        project_name = self.state.get("current_project")
        cluster_scope = self.get_current_cluster_scope()
        if not project_name or cluster_scope is None:
            self.saved_cluster_artifact_dd.options = []
            self.saved_cluster_artifact_dd.value = None
            return
        artifacts = list_cluster_artifacts(
            self.project_root,
            project_name,
            cluster_scope["source_scope"],
            cluster_scope.get("source_name"),
        )
        options = [(item.get("label", item.get("artifact_id")), item.get("artifact_id")) for item in artifacts]
        self.saved_cluster_artifact_dd.options = options
        if not options:
            self.saved_cluster_artifact_dd.value = None
            return
        valid_values = [value for _, value in options]
        if self.saved_cluster_artifact_dd.value not in valid_values:
            self.saved_cluster_artifact_dd.value = valid_values[0]

    def refresh_saved_analysis_runs(self, *_args) -> None:
        project_name = self.saved_project_dd.value
        if not project_name:
            self.saved_analysis_run_dd.options = []
            self.render_object_tree()
            return
        mask_name = None
        spectra_source = None
        if project_name == self.state.get("current_project"):
            if self.state.get("analysis_target_mode") == "whole_image":
                mask_name = "whole_image"
            else:
                mask_name = self.state.get("current_mask_name")
            spectra_source = self.state.get("spectra_mode")
        runs = list_saved_analysis_runs(
            self.project_root,
            project_name,
            mask_name=mask_name,
            spectra_source=spectra_source,
        )
        self.saved_analysis_run_dd.options = runs
        valid_values = [value for _, value in runs]
        if runs and self.saved_analysis_run_dd.value not in valid_values:
            self.saved_analysis_run_dd.value = valid_values[0]
        if not runs:
            self.saved_analysis_run_dd.value = None
        self.render_object_tree()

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
