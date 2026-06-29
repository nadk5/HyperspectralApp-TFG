"""Workflow progression helpers."""

from __future__ import annotations

from . import selectors


WORKFLOW_LABELS = ["Data", "Masks", "Despiking", "Clustering", "Spectral Cleanup", "Analysis", "Results"]
WORKFLOW_TOOL_IDS = ["data", "mask", "despiking", "clustering", "spectral_cleanup", "analysis", "results"]


def get_selected_tool_id(state) -> str:
    return WORKFLOW_TOOL_IDS[min(state.get("workflow_tab_index", 0), len(WORKFLOW_TOOL_IDS) - 1)]


def get_max_unlocked_workflow_step(state) -> int:
    if not selectors.has_loaded_dataset(state):
        return 0
    if not selectors.has_analysis_area(state):
        return 1
    if not state.get("results_ready"):
        return 5
    return 6


def get_next_step_guidance(state):
    current_step = min(state.get("workflow_tab_index", 0), len(WORKFLOW_LABELS) - 1)
    if state.get("workflow_mode") == "review_analysis":
        if current_step == len(WORKFLOW_LABELS) - 1:
            return ("Results", False, "Reviewing a saved analysis run. This view shows saved outputs and does not rerun analyses automatically.")
        return (WORKFLOW_LABELS[current_step], False, "Review mode: you can inspect tools and context, but the saved analysis remains read-only.")
    if current_step == 0:
        return ("Data", selectors.has_loaded_dataset(state), "Load a dataset to make mask and preparation tools available.")
    if current_step == 1:
        return ("Masks", selectors.has_analysis_area(state), "Choose an active mask or switch to whole-image processing before preparing spectra.")
    if current_step == 2:
        return ("Despiking", True, "Inspect spectra, detect spikes, or create corrected spectra for analysis.")
    if current_step == 3:
        return ("Clustering", True, "Cluster the active mask, manage cluster visibility, or save selected clusters as a new mask.")
    if current_step == 4:
        return ("Spectral Cleanup", True, "Remove the most spectrally deviant pixels from the active mask or selected clusters.")
    if current_step == 5:
        return ("Analysis", bool(state.get("results_ready")), "Run analyses to populate the Results tool.")
    return (WORKFLOW_LABELS[current_step], False, "Results are available for review and saving.")


def get_disabled_tools(state):
    max_step = get_max_unlocked_workflow_step(state)
    if state.get("current_project") and not selectors.has_loaded_dataset(state):
        max_step = max(max_step, 1)
    return [
        tool_id
        for tool_id, step in zip(WORKFLOW_TOOL_IDS, range(len(WORKFLOW_TOOL_IDS)))
        if step > max_step
    ]


def sync_analysis_target_mode(state) -> str:
    if hasattr(state, "sync_analysis_target_mode"):
        return state.sync_analysis_target_mode()
    state["analysis_target_mode"] = "whole_image" if selectors.uses_whole_image(state) else "mask"
    return state["analysis_target_mode"]


def clear_analysis_cache(state) -> dict[str, bool]:
    """Clear analysis state and report UI output areas that should be refreshed."""

    clear_shared_tool_output = state.get("tool_output_owner") == "results"
    state.clear_analysis()
    return {
        "clear_analysis_output": True,
        "clear_results_output": True,
        "clear_tool_output": clear_shared_tool_output,
        "clear_results_action_feedback": True,
    }


def clear_prepare_cache(state, *, retain_corrected_cube: bool = False) -> dict[str, bool]:
    """Clear preparation state and report UI output areas that should be refreshed."""

    clear_shared_tool_output = state.get("tool_output_owner") in {
        "despiking",
        "clustering",
        "spectral_cleanup",
        "results",
    }
    state.clear_preparation(retain_corrected_cube=retain_corrected_cube)
    return {
        "clear_spike_stats": not retain_corrected_cube,
        "clear_tool_output": clear_shared_tool_output,
        "clear_analysis_output": True,
        "clear_results_output": True,
        "clear_results_action_feedback": True,
    }


def clear_workflow_objects_for_review(state) -> dict[str, bool]:
    """Clear mutable workflow state before entering saved-analysis review mode."""

    state.clear_workflow_objects_for_review()
    return {
        "disconnect_active_selector": True,
        "close_workspace_figure": True,
        "clear_tool_output": True,
    }
