"""Pending save-recovery helpers for project bootstrap flows."""

from __future__ import annotations

from storage.project_store import save_project


def get_pending_project_action(state):
    return state.get("pending_project_action")


def set_pending_project_action(state, kind, origin_tool, payload=None) -> None:
    state.set_pending_project_action(kind, origin_tool=origin_tool, payload=payload)


def clear_pending_project_action(state) -> None:
    state.clear_pending_project_action()


def bootstrap_project(
    state,
    *,
    project_root: str,
    project_name: str,
    workflow_metadata,
    persist_despike_state=None,
):
    """Create a project from the current dataset and persist related preparation state."""

    result = save_project(
        project_root=project_root,
        project_name=project_name,
        cube_data=state["cube_data"],
        waves=state["waves"],
        raw_file_path=state.get("raw_file_path"),
        workflow_metadata=workflow_metadata,
    )
    if state.get("correction_df") is not None or state.get("spike_outlier_df") is not None:
        if persist_despike_state is not None:
            persist_despike_state(project_name=project_name)
    return result


def attach_project_after_bootstrap(state, project_name: str):
    """Attach the current workflow to a newly saved project and clear pending recovery."""

    pending_action = get_pending_project_action(state)
    state["current_project"] = project_name
    clear_pending_project_action(state)
    return pending_action


def restore_pending_project_action(state, pending_action) -> None:
    """Restore a pending action after project dropdowns/storage have refreshed."""

    if not pending_action:
        return
    if hasattr(state, "set_pending_project_action"):
        state.set_pending_project_action(
            pending_action.get("kind"),
            origin_tool=pending_action.get("origin_tool"),
            payload=pending_action.get("payload"),
        )
        return
    state["pending_project_action"] = pending_action


def build_project_workflow_metadata(state, *, selected_tool_id: str, origin_tool: str | None = None):
    return {
        "origin_tool": origin_tool or selected_tool_id,
        "workflow_mode": state.get("workflow_mode"),
        "review_item_kind": state.get("review_item_kind"),
        "analysis_target_mode": state.get("analysis_target_mode"),
        "current_mask_name": state.get("current_mask_name"),
        "mask_selection_mode": state.get("mask_selection_mode"),
        "spectra_mode": state.get("spectra_mode"),
    }
