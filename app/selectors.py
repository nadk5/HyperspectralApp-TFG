"""Derived runtime-state helpers."""

from __future__ import annotations

import numpy as np

import clustering.service as cluster_service

RAW_CUBE_VERSION = "raw"
CORRECTED_CUBE_VERSION = "corrected"


def uses_whole_image(state) -> bool:
    return state.get("base_mask") is None and state.get("active_joint_mask") is None


def get_full_image_mask(state):
    cube = state.get("cube_data")
    if cube is None:
        return None
    rows, cols = cube.shape[1:]
    return np.ones((rows, cols), dtype=bool)


def get_image_mask_shape(state):
    cube = state.get("cube_data")
    if cube is None:
        return None
    return tuple(cube.shape[1:])


def normalize_mask_for_current_image(state, mask, label="Mask", require_pixels=True):
    if mask is None:
        raise ValueError(f"{label} is missing.")
    normalized = np.asarray(mask).astype(bool, copy=False)
    expected_shape = get_image_mask_shape(state)
    if expected_shape is not None and tuple(normalized.shape) != expected_shape:
        raise ValueError(f"{label} shape {tuple(normalized.shape)} does not match image shape {expected_shape}.")
    if require_pixels and not normalized.any():
        raise ValueError(f"{label} is empty.")
    return normalized


def get_base_mask(state):
    if state.get("active_joint_mask") is not None:
        return state.get("active_joint_mask")
    if uses_whole_image(state):
        return get_full_image_mask(state)
    return state.get("base_mask")


def get_base_preparation_mask(state):
    return get_base_mask(state)


def get_display_mask(state):
    if uses_whole_image(state):
        return None
    if state.get("active_joint_mask") is not None:
        return state.get("active_joint_mask")
    return state.get("base_mask")


def get_active_mask(state):
    if state.get("workflow_mode") == "review_analysis":
        return None
    if uses_whole_image(state):
        return get_full_image_mask(state)
    if state.get("active_joint_mask") is not None and state.get("mask_selection_mode") == "manual":
        return state.get("active_joint_mask")
    if state.get("mask_selection_mode") == "clustered" and state.get("analysis_mask") is not None:
        return state.get("analysis_mask")
    return state.get("base_mask")


def get_active_cube(state):
    if state.get("workflow_mode") == "review_analysis":
        return None
    if get_active_cube_version(state) == CORRECTED_CUBE_VERSION and state.get("corrected_cube_data") is not None:
        return state.get("corrected_cube_data")
    return state.get("cube_data")


def get_active_cube_version(state) -> str:
    if state.get("spectra_mode") == CORRECTED_CUBE_VERSION and state.get("corrected_cube_data") is not None:
        return CORRECTED_CUBE_VERSION
    return RAW_CUBE_VERSION


def set_active_cube_version(state, mode) -> str:
    requested = CORRECTED_CUBE_VERSION if str(mode) == CORRECTED_CUBE_VERSION else RAW_CUBE_VERSION
    effective = requested
    if requested == CORRECTED_CUBE_VERSION and state.get("corrected_cube_data") is None:
        effective = RAW_CUBE_VERSION
    state["spectra_mode"] = effective
    return effective


def has_loaded_dataset(state) -> bool:
    return state.get("cube_data") is not None and state.get("waves") is not None


def has_mask(state) -> bool:
    return state.get("base_mask") is not None or state.get("active_joint_mask") is not None


def has_clustered_roi(state) -> bool:
    return state.get("roi_mask") is not None and state.get("cluster_label_map") is not None


def has_analysis_area(state) -> bool:
    return has_loaded_dataset(state) and (uses_whole_image(state) or has_mask(state))


def has_corrected_cube(state) -> bool:
    return state.get("corrected_cube_data") is not None


def active_mask_has_pixels(state) -> bool:
    mask = get_active_mask(state)
    return mask is not None and bool(np.asarray(mask).astype(bool).any())


def mask_needs_save(state) -> bool:
    if uses_whole_image(state) or not has_mask(state):
        return False
    if state.get("mask_dirty"):
        return True
    if state.get("current_mask_name") in (None, "unsaved_selection"):
        return True
    if state.get("current_project") is None:
        return True
    return False


def get_active_mask_pixels(state):
    mask = get_active_mask(state)
    return int(mask.sum()) if mask is not None else None


def get_analysis_area_label(state) -> str:
    if state.get("workflow_mode") == "review_analysis":
        return "None"
    active_context = state.get("active_mask_context") or {}
    if active_context.get("active_mask_count", 0) > 1 and state.get("mask_selection_mode") != "clustered":
        return f"Joint active masks ({int(active_context.get('active_mask_count', 0))})"
    if uses_whole_image(state):
        return "Whole image"
    if state.get("mask_selection_mode") == "clustered" and has_clustered_roi(state):
        return f"{state.get('current_mask_name') or 'Prepared cluster mask'}"
    return state.get("current_mask_name") or "None"


def get_analysis_storage_name(state):
    if state.get("workflow_mode") == "review_analysis":
        return None
    if uses_whole_image(state):
        return "whole_image"
    active_context = state.get("active_mask_context") or {}
    if active_context.get("active_mask_count", 0) > 1:
        return "active_joint_mask"
    return state.get("current_mask_name")


def get_selected_cluster_ids(state):
    selected = state.get("cluster_selection_ids")
    if selected:
        return [int(value) for value in selected]
    return [int(value) for value in state.get("selected_clusters", [])]


def get_cluster_state(state):
    return state.get("cluster_state")


def has_cluster_state(state) -> bool:
    return get_cluster_state(state) is not None and has_clustered_roi(state)


def get_cluster_registry(state, cluster_state=None):
    return cluster_service.get_cluster_registry(cluster_state or get_cluster_state(state) or {})


def get_active_cluster_ids(state, cluster_state=None):
    return cluster_service.get_active_cluster_ids(cluster_state or get_cluster_state(state) or {})


def get_working_cluster_ids(state, cluster_state=None):
    return cluster_service.get_working_cluster_ids(cluster_state or get_cluster_state(state) or {})


def get_analysis_cluster_ids(state, cluster_state=None):
    cluster_state = cluster_state or get_cluster_state(state)
    if not cluster_state:
        return [int(v) for v in state.get("analysis_cluster_ids", [])]
    return cluster_service.get_analysis_cluster_ids(cluster_state)


def get_visible_cluster_ids(state, cluster_state=None):
    cluster_state = cluster_state or get_cluster_state(state)
    if not cluster_state:
        return [int(v) for v in state.get("visible_cluster_ids", [])]
    return cluster_service.get_visible_cluster_ids(cluster_state)


def get_cluster_node(state, cluster_id, cluster_state=None):
    return cluster_service.get_cluster_node(cluster_id, cluster_state or get_cluster_state(state) or {})


def get_cluster_display_name(state, cluster_id, cluster_state=None):
    return cluster_service.get_cluster_display_name(cluster_id, cluster_state or get_cluster_state(state) or {})


def get_cluster_color(state, cluster_id, cluster_state=None):
    return cluster_service.get_cluster_color(cluster_id, cluster_state or get_cluster_state(state) or {})


def get_cluster_colors(state, cluster_ids, cluster_state=None):
    return cluster_service.get_cluster_colors(cluster_ids, cluster_state or get_cluster_state(state) or {})
