"""Project bootstrap and pending-action recovery controller."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import app.despike_state as app_despike_state
import app.recovery as app_recovery
from app.save_rules import describe_project_recovery


class ProjectRecoveryController:
    """Own save-project-first flows for unsaved workflow actions."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        button_loading: Callable[[Any, str], AbstractContextManager],
        set_status: Callable[[str], None],
        get_selected_tool_id: Callable[[], str],
        select_tool_context: Callable[[str], None],
        refresh_projects: Callable[[], None],
        refresh_masks: Callable[[], None],
        refresh_cluster_artifacts: Callable[[], None],
        sync_project_dropdowns: Callable[[str | None], None],
        update_summary: Callable[[], None],
        refresh_visible_ui: Callable[[], None],
        render_cluster_controls: Callable[[], None],
        get_cluster_state: Callable[[], Any],
        spike_threshold,
        recovery_project_name_text,
        new_project_name_text,
        cluster_project_name_text,
        save_pending_project_button,
        save_project_for_cluster_button,
        handlers_provider: Callable[[], dict[str, Callable[..., Any]]],
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.button_loading = button_loading
        self.set_status = set_status
        self.get_selected_tool_id = get_selected_tool_id
        self.select_tool_context = select_tool_context
        self.refresh_projects = refresh_projects
        self.refresh_masks = refresh_masks
        self.refresh_cluster_artifacts = refresh_cluster_artifacts
        self.sync_project_dropdowns = sync_project_dropdowns
        self.update_summary = update_summary
        self.refresh_visible_ui = refresh_visible_ui
        self.render_cluster_controls = render_cluster_controls
        self.get_cluster_state = get_cluster_state
        self.spike_threshold = spike_threshold
        self.recovery_project_name_text = recovery_project_name_text
        self.new_project_name_text = new_project_name_text
        self.cluster_project_name_text = cluster_project_name_text
        self.save_pending_project_button = save_pending_project_button
        self.save_project_for_cluster_button = save_project_for_cluster_button
        self.handlers_provider = handlers_provider

    def suggest_new_project_name(self) -> str:
        from storage.project_paths import get_new_york_timestamp

        return f"project_{get_new_york_timestamp()}"

    def get_pending_project_action(self):
        return app_recovery.get_pending_project_action(self.state)

    def set_pending_project_action(self, kind, origin_tool, payload=None) -> None:
        app_recovery.set_pending_project_action(self.state, kind, origin_tool, payload=payload)

    def clear_pending_project_action(self) -> None:
        app_recovery.clear_pending_project_action(self.state)

    def build_project_workflow_metadata(self, origin_tool=None):
        return app_recovery.build_project_workflow_metadata(
            self.state,
            selected_tool_id=self.get_selected_tool_id(),
            origin_tool=origin_tool,
        )

    def _persist_despike_state_for_project(self, *, project_name: str, source: str = "project"):
        return app_despike_state.persist_project_despike_state(
            self.state,
            self.project_root,
            project_name=project_name,
            threshold=float(self.spike_threshold.value),
            source=source,
        )

    def bootstrap_project(self, project_name, origin_tool=None):
        return app_recovery.bootstrap_project(
            self.state,
            project_root=self.project_root,
            project_name=project_name,
            workflow_metadata=self.build_project_workflow_metadata(origin_tool=origin_tool),
            persist_despike_state=lambda project_name: self._persist_despike_state_for_project(
                project_name=project_name,
                source="project",
            ),
        )

    def queue_project_recovery_for_clustering(self, action_key):
        self.set_pending_project_action(action_key, origin_tool="clustering")
        candidate_name = self.cluster_project_name_text.value.strip()
        if candidate_name == "" or os.path.isdir(os.path.join(self.project_root, candidate_name)):
            self.cluster_project_name_text.value = self.suggest_new_project_name()
        self.select_tool_context("clustering")
        self.render_cluster_controls()
        self.set_status(describe_project_recovery(action_key)["status_message"])

    def queue_project_recovery(self, action_key, origin_tool, *, project_name_widget, status_message):
        self.set_pending_project_action(action_key, origin_tool=origin_tool)
        candidate_name = project_name_widget.value.strip()
        if candidate_name == "" or os.path.isdir(os.path.join(self.project_root, candidate_name)):
            project_name_widget.value = self.suggest_new_project_name()
        self.select_tool_context(origin_tool)
        self.refresh_visible_ui()
        self.set_status(status_message)

    def resume_pending_project_action(self) -> bool:
        pending_action = self.get_pending_project_action()
        if not pending_action:
            return False
        action_kind = pending_action.get("kind")
        handler = self.handlers_provider().get(action_kind)
        if handler is None:
            return False
        self.set_status(describe_project_recovery(action_kind)["resume_message"])
        handler()
        return True

    def complete_project_bootstrap(self, project_name, *, origin_tool=None, post_refresh_callback=None):
        result = self.bootstrap_project(project_name, origin_tool=origin_tool)
        pending_action = app_recovery.attach_project_after_bootstrap(self.state, project_name)
        self.refresh_projects()
        self.refresh_masks()
        self.refresh_cluster_artifacts()
        self.sync_project_dropdowns(project_name)
        if post_refresh_callback is not None:
            post_refresh_callback()
        app_recovery.restore_pending_project_action(self.state, pending_action)
        if self.resume_pending_project_action():
            return result, True
        self.update_summary()
        self.refresh_visible_ui()
        return result, False

    def save_project_and_resume_action(self, _=None):
        with self.button_loading(self.save_pending_project_button, "Saving project...") as active:
            if not active:
                return
            if self.state.get("cube_data") is None:
                self.set_status("Load a dataset first.")
                return
            pending_action = self.get_pending_project_action()
            if not pending_action:
                self.set_status("No pending save action is waiting for project bootstrap.")
                return
            project_name = self.recovery_project_name_text.value.strip()
            if project_name == "":
                self.set_status("Provide a project name to save this unsaved session.")
                return
            project_dir = os.path.join(self.project_root, project_name)
            if os.path.isdir(project_dir):
                self.set_status(
                    "This unsaved session must be saved as a new project. "
                    "That project name already exists; choose a different new name."
                )
                return
            try:
                result, resumed = self.complete_project_bootstrap(
                    project_name,
                    origin_tool=pending_action.get("origin_tool"),
                )
                if resumed:
                    return
                self.set_status(f"Project saved. Folder: {result['project_dir']}")
            except Exception as e:
                self.set_status(f"Save project failed: {type(e).__name__}: {e}")

    def save_current_project_from_status(self, project_name=None):
        if self.state.get("cube_data") is None:
            self.set_status("Load a dataset first.")
            return
        if self.state.get("current_project"):
            self.set_status(f"Current session is already attached to project '{self.state['current_project']}'.")
            return
        candidate_name = (project_name if project_name is not None else self.new_project_name_text.value).strip()
        if candidate_name == "":
            if project_name is not None:
                self.set_status("Enter a project name before saving.")
                return
            candidate_name = self.suggest_new_project_name()
        self.new_project_name_text.value = candidate_name
        project_dir = os.path.join(self.project_root, candidate_name)
        if os.path.isdir(project_dir):
            self.set_status(
                "This session is not linked to a project yet. "
                "That project name already exists; choose a different new name."
            )
            return
        try:
            result = self.bootstrap_project(candidate_name, origin_tool="ribbon_save_project")
            app_recovery.attach_project_after_bootstrap(self.state, candidate_name)
            self.refresh_projects()
            self.refresh_masks()
            self.refresh_cluster_artifacts()
            self.sync_project_dropdowns(candidate_name)
            self.update_summary()
            self.refresh_visible_ui()
            self.set_status(f"Project saved. Folder: {result['project_dir']}")
        except Exception as e:
            self.set_status(f"Save project failed: {type(e).__name__}: {e}")

    def save_project_for_clustering_action(self, _=None):
        with self.button_loading(self.save_project_for_cluster_button, "Saving project...") as active:
            if not active:
                return
            if self.state.get("cube_data") is None:
                self.set_status("Load an image first.")
                return
            cluster_state = self.get_cluster_state()
            if not cluster_state:
                self.set_status("Run clustering first, then save the project for this cluster artifact.")
                return
            project_name = self.cluster_project_name_text.value.strip()
            if project_name == "":
                self.set_status("Provide a project name to save this unsaved session.")
                return
            project_dir = os.path.join(self.project_root, project_name)
            if os.path.isdir(project_dir):
                self.set_status(
                    "This unsaved clustering session must be saved as a new project. "
                    "That project name already exists; choose a different new name."
                )
                return
            try:
                result, resumed = self.complete_project_bootstrap(
                    project_name,
                    origin_tool="clustering",
                    post_refresh_callback=self.render_cluster_controls,
                )
                if resumed:
                    return
                self.set_status(f"Project saved. Folder: {result['project_dir']}")
            except Exception as e:
                self.set_status(f"Save project failed: {type(e).__name__}: {e}")
