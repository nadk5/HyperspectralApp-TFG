"""Lightweight save-readiness rules for persistent workflow actions."""

from __future__ import annotations

from typing import Any


_PROJECT_RECOVERY_ACTION_LABELS = {
    "save_analysis_run": "save analysis run",
    "save_clustering_snapshot": "save cluster artifact",
    "save_prepared_selection_as_mask": "save selection as mask",
    "save_prepared_selection_as_mask_apply_current": "save selection as mask and apply as current",
    "save_prepared_selection_as_mask_replace_subset": "save selection as mask and replace active subset",
    "save_spectral_cleanup_mask": "save cleaned mask",
    "save_spectral_cleanup_mask_apply_current": "save cleaned mask and apply as current",
    "save_spectral_cleanup_mask_replace_subset": "save cleaned mask and replace active subset",
    "save_spectral_cleanup_cluster_artifact": "save cleaned cluster artifact",
}


def _context(state: Any) -> dict[str, Any]:
    return dict(state.get("current_analysis_context") or {})


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _is_unsaved_name(value: Any) -> bool:
    text = _normalize_text(value).lower()
    return text in ("", "none", "n/a", "unsaved_selection")


def get_current_analysis_anchor(state: Any) -> dict[str, Any]:
    context = _context(state)
    analysis_input = dict(context.get("analysis_input") or {})

    target_mode = context.get("analysis_target_mode") or state.get("analysis_target_mode")
    mask_mode = context.get("mask_mode")
    prepared_input = context.get("prepared_input")
    area_mode = context.get("area_mode")
    mask_name = context.get("mask_name")
    current_mask_name = state.get("current_mask_name")
    artifact_id = analysis_input.get("source_artifact_id") or state.get("current_cluster_artifact_id")
    active_mask_context = context.get("active_mask_context") or analysis_input.get("active_mask_context") or state.get("active_mask_context")

    if target_mode == "whole_image" or mask_mode == "whole_image":
        return {
            "kind": "whole_image",
            "saved": True,
            "label": "Whole image",
            "required_action": None,
        }

    if prepared_input == "selected_clusters" or area_mode == "selected_clusters":
        if state.get("cluster_dirty"):
            return {
                "kind": "dirty_cluster_artifact",
                "saved": False,
                "label": "Unsaved cluster artifact changes",
                "required_action": "save_cluster_artifact",
            }
        if not _is_unsaved_name(artifact_id):
            return {
                "kind": "saved_cluster_artifact",
                "saved": True,
                "label": f"Cluster artifact: {artifact_id}",
                "required_action": None,
            }
        return {
            "kind": "unsaved_cluster_selection",
            "saved": False,
            "label": "Unsaved cluster selection",
            "required_action": "save_cluster_artifact",
        }

    if active_mask_context and int(active_mask_context.get("active_mask_count", 0) or 0) > 0:
        names = list(active_mask_context.get("active_mask_names") or [])
        label = "Active masks"
        if names:
            label = f"Active masks: {', '.join(str(name) for name in names[:3])}"
            if len(names) > 3:
                label += f" + {len(names) - 3} more"
        return {
            "kind": "active_masks",
            "saved": True,
            "label": label,
            "required_action": None,
        }

    if not _is_unsaved_name(mask_name):
        return {
            "kind": "saved_mask",
            "saved": True,
            "label": f"Mask: {mask_name}",
            "required_action": None,
        }

    if not _is_unsaved_name(current_mask_name):
        return {
            "kind": "saved_mask",
            "saved": True,
            "label": f"Mask: {current_mask_name}",
            "required_action": None,
        }

    return {
        "kind": "unsaved_mask",
        "saved": False,
        "label": "Unsaved mask",
        "required_action": "save_mask",
    }


def get_mask_save_status(state: Any) -> dict[str, Any]:
    if state.get("cube_data") is None:
        return {
            "can_save": False,
            "required_action": None,
            "message": "Load an image first.",
        }
    if state.get("base_mask") is None:
        return {
            "can_save": False,
            "required_action": None,
            "message": "Create or load a mask first.",
        }
    if _normalize_text(state.get("current_project")) == "":
        return {
            "can_save": True,
            "required_action": "save_project",
            "message": "Saving this mask will also create a new project for the current session.",
        }
    return {
        "can_save": True,
        "required_action": None,
        "message": f"Mask will be saved into project '{state.get('current_project')}'.",
    }


def get_analysis_save_status(state: Any) -> dict[str, Any]:
    if state.get("workflow_mode") == "review_analysis":
        return {
            "can_save_analysis_run": False,
            "reason": "review_mode",
            "required_action": None,
            "message": "Saved analysis review mode is read-only.",
            "anchor": None,
        }

    if state.get("current_analysis_result") is None or state.get("current_analysis_context") is None:
        return {
            "can_save_analysis_run": False,
            "reason": "analysis_missing",
            "required_action": None,
            "message": "Run analyses before saving an analysis run.",
            "anchor": None,
        }

    if _normalize_text(state.get("current_project")) == "":
        return {
            "can_save_analysis_run": False,
            "reason": "project_missing",
            "required_action": "save_project",
            "message": "Save the project first before saving this analysis run.",
            "anchor": None,
        }

    anchor = get_current_analysis_anchor(state)
    if anchor.get("saved"):
        return {
            "can_save_analysis_run": True,
            "reason": None,
            "required_action": None,
            "message": f"Analysis run is ready to save using {anchor.get('label', 'the current analysis area')}.",
            "anchor": anchor,
        }

    required_action = anchor.get("required_action")
    if required_action == "save_cluster_artifact":
        message = "Save or update the current cluster artifact first before saving this analysis run."
    elif required_action == "save_mask":
        message = "Save the current mask first before saving this analysis run."
    else:
        message = "Stabilize the current analysis area before saving this analysis run."

    return {
        "can_save_analysis_run": False,
        "reason": anchor.get("kind"),
        "required_action": required_action,
        "message": message,
        "anchor": anchor,
    }


def get_cluster_artifact_save_status(state: Any) -> dict[str, Any]:
    if state.get("workflow_mode") == "review_analysis":
        return {
            "can_save": False,
            "required_action": None,
            "message": "Saved analysis review mode is read-only.",
        }
    if _normalize_text(state.get("current_project")) == "":
        return {
            "can_save": False,
            "required_action": "save_project",
            "message": "Save the project first before saving this cluster artifact.",
        }
    if state.get("cluster_dirty") and _is_unsaved_name(state.get("current_cluster_artifact_id")):
        return {
            "can_save": True,
            "required_action": None,
            "message": "Save the new cluster artifact before continuing.",
        }
    return {
        "can_save": True,
        "required_action": None,
        "message": "Cluster artifact is ready to save.",
    }


def get_cleanup_mask_save_status(state: Any) -> dict[str, Any]:
    if state.get("workflow_mode") == "review_analysis":
        return {
            "can_save": False,
            "required_action": None,
            "message": "Saved analysis review mode is read-only.",
        }
    if _normalize_text(state.get("current_project")) == "":
        return {
            "can_save": False,
            "required_action": "save_project",
            "message": "Save the project first before saving this cleaned mask.",
        }
    return {
        "can_save": True,
        "required_action": None,
        "message": "Cleaned mask is ready to save.",
    }


def get_cleanup_cluster_artifact_save_status(state: Any) -> dict[str, Any]:
    if state.get("workflow_mode") == "review_analysis":
        return {
            "can_save": False,
            "required_action": None,
            "message": "Saved analysis review mode is read-only.",
        }
    if _normalize_text(state.get("current_project")) == "":
        return {
            "can_save": False,
            "required_action": "save_project",
            "message": "Save the project first before saving this cleaned cluster artifact.",
        }
    return {
        "can_save": True,
        "required_action": None,
        "message": "Cleaned cluster artifact is ready to save.",
    }


def describe_project_recovery(action_key: str | None) -> dict[str, str]:
    action_label = _PROJECT_RECOVERY_ACTION_LABELS.get(action_key, "continue the pending save action")
    return {
        "action_label": action_label,
        "status_message": (
            "This result belongs to an unsaved session. "
            f"Save the project first, then we'll continue '{action_label}'."
        ),
        "resume_message": f"Project saved. Continuing with '{action_label}'...",
    }
