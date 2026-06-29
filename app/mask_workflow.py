"""Application-service helpers for mask preview save/apply workflows."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import Any
import os

from masks.active import build_active_mask_selection, load_active_masks_from_project
from storage.mask_store import save_mask_to_project
from storage.project_paths import get_new_york_timestamp


def apply_mask_mode_state(state: MutableMapping[str, Any]) -> None:
    """Reset mask display mode before recomputing the active mask view."""

    state["active_mask_mode"] = "original"


def reset_buffered_mask_state(state: MutableMapping[str, Any]) -> None:
    """Clear the cached buffered mask and return to the original active mask view."""

    state["buffered_mask"] = None
    state["active_mask_mode"] = "original"


def activate_saved_masks(
    state: MutableMapping[str, Any],
    *,
    project_root: str,
    mask_names: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Load saved project masks, build the active joint mask, and install it in state."""

    if state.get("current_project") in (None, ""):
        raise ValueError("Open or save a project before activating saved masks.")
    if state.get("cube_data") is None:
        raise ValueError("Load the project dataset before activating masks.")

    entries = load_active_masks_from_project(
        project_root,
        state["current_project"],
        list(mask_names or []),
    )
    selection = build_active_mask_selection(
        entries,
        image_shape=tuple(state["cube_data"].shape[1:3]),
        raw_file_path=state.get("raw_file_path"),
        project_name=state.get("current_project"),
    )
    context = selection["active_mask_context"]
    active_names = list(context.get("active_mask_names") or [])
    display_name = active_names[0] if len(active_names) == 1 else f"active_joint_{len(active_names)}_masks"
    state.set_active_masks(
        active_masks=selection["active_masks"],
        joint_mask=selection["active_joint_mask"],
        origin_map=selection["active_mask_origin_map"],
        overlap_mask=selection["active_mask_overlap_mask"],
        context=context,
        display_name=display_name,
    )
    return context


def clear_active_and_base_masks(state: MutableMapping[str, Any]) -> None:
    """Clear active-mask grouping and the current base mask domain."""

    if hasattr(state, "clear_active_masks"):
        state.clear_active_masks()
    else:
        state["active_masks"] = {}
        state["active_joint_mask"] = None
        state["active_mask_origin_map"] = None
        state["active_mask_overlap_mask"] = None
        state["active_mask_context"] = None
        state["cleanup_source_mask_name"] = None

    if hasattr(state, "clear_base_mask"):
        state.clear_base_mask()
    else:
        state["base_mask"] = None
        state["analysis_mask"] = None
        state["full_mask"] = None
        state["buffered_mask"] = None
        state["spectral_cleanup_state"] = None
        state["mask_source"] = "none"
        state["mask_selection_mode"] = "manual"
        state["active_mask_mode"] = "original"
        state["mask_dirty"] = False
        state["current_mask_name"] = None
        state["analysis_target_mode"] = "whole_image"


def apply_mask_selection_mode_state(
    state: MutableMapping[str, Any],
    new_mode: str,
    *,
    has_cluster_state: bool,
) -> dict[str, Any]:
    """Apply mask selection mode rules and report what the UI should show next."""

    state["mask_selection_mode"] = new_mode
    if new_mode == "manual":
        if state.get("base_mask") is not None:
            state["analysis_mask"] = state["base_mask"].copy()
            state["full_mask"] = state["base_mask"].copy()
        return {
            "accepted": True,
            "mode": "manual",
            "status": "Base mask mode enabled.",
        }

    if not has_cluster_state:
        state["mask_selection_mode"] = "manual"
        return {
            "accepted": False,
            "mode": "manual",
            "status": "No cluster preparation is available yet. Run clustering first.",
        }

    state["active_mask_mode"] = "original"
    return {
        "accepted": True,
        "mode": "clustered",
        "status": "Cluster preparation is active. Manage clusters in the Clustering tool.",
    }


def set_pending_mask_preview(
    state: MutableMapping[str, Any],
    mask: Any,
    *,
    source_type: str,
    source_label: str,
    normalize_mask: Callable[[Any, str], Any],
    timestamp_provider: Callable[[], str],
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Store a normalized pending mask preview in application state."""

    normalized = normalize_mask(mask, source_label)
    state["pending_mask_preview"] = {
        "mask_array": normalized.copy(),
        "source_type": source_type,
        "source_label": source_label,
        "metadata": dict(metadata or {}),
        "pixel_count": int(normalized.sum()),
        "created_at": timestamp_provider(),
    }
    return normalized


def clear_pending_mask_preview(state: MutableMapping[str, Any]) -> None:
    state["pending_mask_preview"] = None


def ensure_project_for_mask_preview(
    state: MutableMapping[str, Any],
    *,
    project_root: str,
    requested_project_name: str,
    bootstrap_project: Callable[[str], Any],
) -> str:
    """Return the current project, creating a new project for a pending mask if needed."""

    if state.get("current_project"):
        return state["current_project"]
    project_name = str(requested_project_name or "").strip()
    if project_name == "":
        raise ValueError("Enter a project name before saving this mask.")
    project_dir = os.path.join(project_root, project_name)
    if os.path.isdir(project_dir):
        raise ValueError("That project name already exists; choose a different new project name.")
    bootstrap_project(project_name)
    state["current_project"] = project_name
    return project_name


def save_mask_preview(
    state: MutableMapping[str, Any],
    *,
    project_root: str,
    project_name: str,
    mask_name: str,
    apply_mode: str,
) -> dict[str, Any]:
    """Persist the current pending mask preview as a project mask."""

    preview = state.get("pending_mask_preview")
    if not preview or preview.get("mask_array") is None:
        raise ValueError("No pending mask preview is available to save.")
    mask_name = str(mask_name or "").strip()
    if mask_name == "":
        raise ValueError("Enter a new mask name before saving or applying this mask.")

    metadata = {
        "source_type": preview.get("source_type") or "mask_preview",
        "creation_method": preview.get("source_type") or "mask_preview",
        "source_label": preview.get("source_label"),
        "created_at": preview.get("created_at") or get_new_york_timestamp(),
        "raw_image_path": state.get("raw_file_path"),
        "project": project_name,
        "pixel_count": int(preview.get("pixel_count", 0) or 0),
        "apply_mode": apply_mode,
        **dict(preview.get("metadata") or {}),
    }
    return save_mask_to_project(
        project_root=project_root,
        project_name=project_name,
        cube_data=state["cube_data"],
        waves=state["waves"],
        full_mask=preview["mask_array"],
        raw_file_path=state.get("raw_file_path"),
        mask_name=mask_name,
        mask_metadata=metadata,
    )


def active_mask_names_after_add(state: MutableMapping[str, Any], saved_mask_name: str) -> list[str]:
    """Return active mask names after appending one saved preview mask."""

    active_names = list((state.get("active_mask_context") or {}).get("active_mask_names") or [])
    if not active_names and state.get("current_mask_name"):
        active_names = [state["current_mask_name"]]
    active_names = [name for name in active_names if name]
    if saved_mask_name not in active_names:
        active_names.append(saved_mask_name)
    return active_names


__all__ = [
    "active_mask_names_after_add",
    "activate_saved_masks",
    "apply_mask_mode_state",
    "apply_mask_selection_mode_state",
    "clear_active_and_base_masks",
    "clear_pending_mask_preview",
    "ensure_project_for_mask_preview",
    "reset_buffered_mask_state",
    "save_mask_preview",
    "set_pending_mask_preview",
]
