"""Application-service helpers for clustering workflow state."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import Any

import numpy as np

from app.selectors import uses_whole_image
from clustering.algorithms import compute_cluster_mean_spectra, compute_cluster_mode_spectra
from masks.geometry import build_analysis_mask_from_clusters


def set_current_cluster_scope(state: MutableMapping[str, Any], source_scope, source_name=None) -> None:
    scope = str(source_scope or "whole_image").strip().lower()
    if scope in {"whole_image", "whole-image", "wholeimage", "full_image", "full-image"}:
        state["current_cluster_source_scope"] = "whole_image"
        state["current_cluster_source_name"] = None
        return
    state["current_cluster_source_scope"] = "mask"
    state["current_cluster_source_name"] = None if source_name is None else str(source_name).strip()


def sync_current_cluster_scope_from_context(state: MutableMapping[str, Any]) -> None:
    if uses_whole_image(state):
        set_current_cluster_scope(state, "whole_image")
    elif (state.get("active_mask_context") or {}).get("active_mask_count", 0) > 1:
        set_current_cluster_scope(state, "mask", state.get("current_mask_name") or "active_joint_mask")
    else:
        set_current_cluster_scope(state, "mask", state.get("current_mask_name"))


def get_current_cluster_scope(state: MutableMapping[str, Any]) -> dict[str, Any] | None:
    scope = state.get("current_cluster_source_scope")
    if not scope:
        sync_current_cluster_scope_from_context(state)
        scope = state.get("current_cluster_source_scope") or "whole_image"
    name = state.get("current_cluster_source_name")
    if scope == "mask" and not name:
        return None
    return {
        "source_scope": scope,
        "source_name": name,
    }


def clear_cluster_spectra(state: MutableMapping[str, Any]) -> None:
    state["cluster_mean_spectra"] = None
    state["cluster_mode_spectra"] = None
    state["cluster_spectra_cache"] = None


def refresh_cluster_spectra(
    state: MutableMapping[str, Any],
    cluster_service: Any,
    *,
    cluster_state: dict[str, Any] | None,
    spectra_cube: Any,
    spectra_mode: str,
) -> None:
    """Refresh cached cluster spectra for the current cube and active clusters."""

    if not cluster_state or spectra_cube is None:
        clear_cluster_spectra(state)
        return
    active_ids = cluster_service.get_active_cluster_ids(cluster_state)
    if not active_ids:
        clear_cluster_spectra(state)
        return
    label_map = np.asarray(cluster_state["cluster_leaf_map"])
    active_key = tuple(int(cluster_id) for cluster_id in active_ids)
    cache = state.get("cluster_spectra_cache") or {}
    if (
        cache.get("cube_id") == id(spectra_cube)
        and cache.get("active_ids") == active_key
        and cache.get("spectra_mode") == spectra_mode
        and cache.get("label_shape") == tuple(label_map.shape)
        and cache.get("label_dtype") == str(label_map.dtype)
        and cache.get("label_map") is not None
        and np.array_equal(cache["label_map"], label_map)
        and cache.get("mean_spectra") is not None
        and cache.get("mode_spectra") is not None
    ):
        state["cluster_mean_spectra"] = cache["mean_spectra"]
        state["cluster_mode_spectra"] = cache["mode_spectra"]
        return

    precomputed_mean_spectra = cluster_state.get("precomputed_mean_spectra")
    if precomputed_mean_spectra is not None:
        precomputed_mean_spectra = np.asarray(precomputed_mean_spectra, dtype=np.float64)
    if (
        spectra_mode == "raw"
        and precomputed_mean_spectra is not None
        and precomputed_mean_spectra.ndim == 2
        and precomputed_mean_spectra.shape[0] == len(active_ids)
        and precomputed_mean_spectra.shape[1] == spectra_cube.shape[0]
    ):
        state["cluster_mean_spectra"] = precomputed_mean_spectra
    else:
        state["cluster_mean_spectra"] = compute_cluster_mean_spectra(
            spectra_cube,
            label_map,
            active_ids,
        )
    state["cluster_mode_spectra"] = compute_cluster_mode_spectra(
        spectra_cube,
        label_map,
        active_ids,
    )
    state["cluster_spectra_cache"] = {
        "cube_id": id(spectra_cube),
        "active_ids": active_key,
        "spectra_mode": spectra_mode,
        "label_shape": tuple(label_map.shape),
        "label_dtype": str(label_map.dtype),
        "label_map": label_map.copy(),
        "mean_spectra": state["cluster_mean_spectra"],
        "mode_spectra": state["cluster_mode_spectra"],
    }


def sync_analysis_mask_from_clusters(
    state: MutableMapping[str, Any],
    cluster_service: Any,
    *,
    normalize_mask: Callable[[Any, str], Any],
    sync_analysis_target_mode: Callable[[], str] | None = None,
    mark_dirty: bool = True,
) -> bool:
    """Update the active analysis mask from current cluster selection."""

    cluster_state = state.get("cluster_state")
    if cluster_state is None or state.get("roi_mask") is None or state.get("cluster_label_map") is None:
        return False
    selected_clusters = cluster_service.get_analysis_cluster_ids(cluster_state)
    derived_mask = build_analysis_mask_from_clusters(
        state["cluster_label_map"],
        selected_clusters,
    )
    state["analysis_mask"] = normalize_mask(derived_mask, "Cluster selection")
    state["full_mask"] = state["analysis_mask"].copy()
    state["mask_source"] = "cluster_selection"
    state["mask_selection_mode"] = "clustered"
    if sync_analysis_target_mode is not None:
        sync_analysis_target_mode()
    else:
        state["analysis_target_mode"] = "mask"
    state["active_mask_mode"] = "original"
    if mark_dirty:
        state["cluster_dirty"] = True
    state["mask_dirty"] = False
    return True


def apply_cluster_state(
    state: MutableMapping[str, Any],
    cluster_service: Any,
    cluster_state: dict[str, Any],
    *,
    normalize_mask: Callable[[Any, str], Any],
    spectra_cube: Any,
    spectra_mode: str,
    sync_analysis_target_mode: Callable[[], str] | None = None,
    mark_dirty: bool = True,
) -> dict[str, Any]:
    """Normalize and install a cluster state into the application state."""

    normalized_state = cluster_service.normalize_cluster_state(cluster_state)
    state["spectral_cleanup_state"] = None
    state["cluster_state"] = normalized_state
    state["mask_selection_mode"] = "clustered"
    state["roi_mask"] = normalized_state["roi_mask"]
    if state.get("base_mask") is None:
        state["base_mask"] = normalize_mask(normalized_state["roi_mask"], "Cluster ROI").copy()
    state["cluster_label_map"] = normalized_state["cluster_leaf_map"]
    active_ids = cluster_service.get_active_cluster_ids(normalized_state)
    cluster_counts_by_id = {
        int(cluster_id): int((normalized_state["cluster_leaf_map"] == int(cluster_id)).sum())
        for cluster_id in active_ids
    }
    state["cluster_counts_by_id"] = cluster_counts_by_id
    state["cluster_source_summary"] = list(normalized_state.get("cluster_source_summary") or [])
    state["cluster_metadata"] = {
        "schema_version": normalized_state.get("schema_version", 2),
        "clustering_method": normalized_state.get("clustering_method", "kmeans"),
        "normalize": normalized_state.get("normalize"),
        "normalization_used": normalized_state.get("normalization_used"),
        "clustering_parameters": dict(normalized_state.get("clustering_parameters") or {}),
        "cluster_counts": [cluster_counts_by_id[int(cluster_id)] for cluster_id in active_ids],
        "suggested_main_cluster": normalized_state.get("suggested_main_cluster"),
        "working_subset_source": normalized_state.get("working_subset_source", "ROI"),
        "source_mask_context": normalized_state.get("source_mask_context"),
        "cluster_source_summary": list(normalized_state.get("cluster_source_summary") or []),
    }
    state["cluster_names"] = [
        cluster_service.get_cluster_display_name(cluster_id, normalized_state)
        for cluster_id in active_ids
    ]
    state["pending_cluster_name_edits"] = {}
    state["cluster_selection_ids"] = list(normalized_state.get("visible_cluster_ids", []))
    state["visible_cluster_ids"] = list(normalized_state.get("visible_cluster_ids", []))
    state["analysis_cluster_ids"] = list(cluster_service.get_analysis_cluster_ids(normalized_state))
    state["selected_clusters"] = list(state["cluster_selection_ids"])
    state["pending_cluster_selection"] = list(state["visible_cluster_ids"])
    state["cluster_dirty"] = bool(mark_dirty)
    state["mask_dirty"] = False
    refresh_cluster_spectra(
        state,
        cluster_service,
        cluster_state=normalized_state,
        spectra_cube=spectra_cube,
        spectra_mode=spectra_mode,
    )
    sync_analysis_mask_from_clusters(
        state,
        cluster_service,
        normalize_mask=normalize_mask,
        sync_analysis_target_mode=sync_analysis_target_mode,
        mark_dirty=mark_dirty,
    )
    return normalized_state


def restore_cluster_bundle_state(
    state: MutableMapping[str, Any],
    cluster_bundle: dict[str, Any],
) -> tuple[str, str | None, dict[str, Any], Any]:
    """Apply bundle-only state and return values needed by UI-owned orchestration."""

    manifest = cluster_bundle.get("manifest", {}) or {}
    parent = manifest.get("parent") or {}
    source_scope = parent.get("source_scope") or cluster_bundle.get("source_scope") or "whole_image"
    source_name = parent.get("source_name") or cluster_bundle.get("source_name")
    cluster_state = dict(cluster_bundle["cluster_state"])
    if cluster_bundle.get("active_mask_context"):
        cluster_state["source_mask_context"] = cluster_bundle.get("active_mask_context")
        cluster_state["cluster_source_summary"] = ((manifest.get("metadata") or {}).get("cluster_source_summary") or [])
        state["active_mask_context"] = cluster_bundle.get("active_mask_context")
        state["active_mask_origin_map"] = cluster_bundle.get("active_mask_origin_map")
        state["active_mask_overlap_mask"] = cluster_bundle.get("active_mask_overlap_mask")
    roi_mask = np.asarray(cluster_bundle.get("roi_mask")).astype(bool)
    cluster_state["roi_mask"] = roi_mask
    cluster_state["cluster_leaf_map"] = np.asarray(cluster_bundle.get("cluster_label_map")).astype(int)
    return source_scope, source_name, cluster_state, roi_mask


def apply_visible_cluster_selection(
    state: MutableMapping[str, Any],
    cluster_service: Any,
    checked_cluster_ids: list[int],
) -> dict[str, Any] | None:
    """Apply pending visible-cluster selection to the current cluster state."""

    cluster_state = state.get("cluster_state")
    if not cluster_state:
        return None
    new_state = cluster_service.apply_visible_clusters(cluster_state, checked_cluster_ids)
    state["cluster_state"] = new_state
    state["mask_selection_mode"] = "clustered"
    state["cluster_selection_ids"] = list(new_state.get("visible_cluster_ids", []))
    state["visible_cluster_ids"] = list(new_state.get("visible_cluster_ids", []))
    state["analysis_cluster_ids"] = list(cluster_service.get_analysis_cluster_ids(new_state))
    state["selected_clusters"] = list(state["cluster_selection_ids"])
    state["pending_cluster_selection"] = list(state["visible_cluster_ids"])
    return new_state


def update_pending_cluster_selection(state: MutableMapping[str, Any], selection_ids: list[int]) -> None:
    state["pending_cluster_selection"] = [int(v) for v in selection_ids]


def update_pending_cluster_name(
    state: MutableMapping[str, Any],
    cluster_service: Any,
    cluster_id: int,
    new_name: str,
) -> None:
    """Record or clear a pending cluster rename for one cluster."""

    cluster_state = state.get("cluster_state")
    if not cluster_state:
        return
    cluster_id = int(cluster_id)
    committed_name = str(
        cluster_service.get_cluster_display_name(cluster_id, cluster_state) or f"Cluster {cluster_id}"
    ).strip()
    proposed_name = str(new_name).strip() or f"Cluster {cluster_id}"
    pending_edits = dict(state.get("pending_cluster_name_edits") or {})
    if proposed_name == committed_name:
        pending_edits.pop(cluster_id, None)
    else:
        pending_edits[cluster_id] = proposed_name
    state["pending_cluster_name_edits"] = pending_edits


def _cluster_name_color(cluster_service: Any, cluster_state: dict[str, Any], cluster_id: int) -> tuple[str, str | None]:
    return (
        cluster_service.get_cluster_display_name(cluster_id, cluster_state),
        cluster_service.get_cluster_color(cluster_id, cluster_state),
    )


def _update_analysis_payload(payload: Any, cluster_service: Any, cluster_state: dict[str, Any]) -> Any:
    if not isinstance(payload, dict):
        return payload
    analysis_input = dict(payload.get("analysis_input") or {})
    selected_cluster_ids = [int(v) for v in analysis_input.get("selected_cluster_ids") or []]
    if selected_cluster_ids:
        names_colors = [_cluster_name_color(cluster_service, cluster_state, cluster_id) for cluster_id in selected_cluster_ids]
        analysis_input["selected_cluster_names"] = [name for name, _color in names_colors]
        analysis_input["selected_cluster_colors"] = [color for _name, color in names_colors]
        payload["analysis_input"] = analysis_input
        if payload.get("selected_clusters") is not None:
            payload["selected_clusters"] = list(selected_cluster_ids)
    return payload


def _update_result_bundle(result_bundle: Any, cluster_service: Any, cluster_state: dict[str, Any]) -> Any:
    if not isinstance(result_bundle, dict):
        return result_bundle
    metadata = dict(result_bundle.get("metadata") or {})
    selected_cluster_ids = [int(v) for v in metadata.get("selected_cluster_ids") or []]
    if selected_cluster_ids:
        names_colors = [_cluster_name_color(cluster_service, cluster_state, cluster_id) for cluster_id in selected_cluster_ids]
        metadata["selected_cluster_names"] = [name for name, _color in names_colors]
        metadata["selected_cluster_colors"] = [color for _name, color in names_colors]
        metadata["region_colors"] = list(metadata["selected_cluster_colors"])
        result_bundle["metadata"] = metadata

    artifacts = dict(result_bundle.get("artifacts") or {})
    cluster_dependency = dict(artifacts.get("cluster_region_dependency") or {})
    if cluster_dependency:
        dependency_ids = [int(v) for v in cluster_dependency.get("selected_cluster_ids") or []]
        names_colors = [_cluster_name_color(cluster_service, cluster_state, cluster_id) for cluster_id in dependency_ids]
        cluster_dependency["selected_cluster_names"] = [name for name, _color in names_colors]
        cluster_dependency["selected_cluster_colors"] = [color for _name, color in names_colors]
        dependency_state = dict(cluster_dependency.get("cluster_state") or {})
        dependency_clusters = dict(dependency_state.get("clusters") or {})
        for cluster_key, cluster_node in dependency_clusters.items():
            try:
                cluster_id = int(cluster_key)
            except Exception:
                continue
            updated_node = dict(cluster_node or {})
            updated_node["name"], updated_node["color"] = _cluster_name_color(
                cluster_service,
                cluster_state,
                cluster_id,
            )
            dependency_clusters[cluster_key] = updated_node
        if dependency_clusters:
            dependency_state["clusters"] = dependency_clusters
            cluster_dependency["cluster_state"] = dependency_state
        artifacts["cluster_region_dependency"] = cluster_dependency
        result_bundle["artifacts"] = artifacts

    region_data = dict(result_bundle.get("region_data") or {})
    region_metadata = []
    for item in list(region_data.get("region_metadata") or []):
        updated_item = dict(item or {})
        if updated_item.get("cluster_id") is not None:
            cluster_id = int(updated_item["cluster_id"])
            name, color = _cluster_name_color(cluster_service, cluster_state, cluster_id)
            updated_item["cluster_name"] = name
            updated_item["label"] = name
            updated_item["cluster_color"] = color
            updated_item["color"] = color
        region_metadata.append(updated_item)
    if region_metadata:
        region_data["region_metadata"] = region_metadata
        result_bundle["region_data"] = region_data
    return result_bundle


def sync_current_analysis_cluster_labels(state: MutableMapping[str, Any], cluster_service: Any) -> None:
    """Refresh current analysis context/result labels after cluster renaming."""

    cluster_state = state.get("cluster_state") or {}
    if isinstance(state.get("current_analysis_context"), dict):
        state["current_analysis_context"] = _update_analysis_payload(
            dict(state["current_analysis_context"]),
            cluster_service,
            cluster_state,
        )
    if isinstance(state.get("current_analysis_result"), dict):
        state["current_analysis_result"] = _update_result_bundle(
            dict(state["current_analysis_result"]),
            cluster_service,
            cluster_state,
        )
    if isinstance(state.get("current_analysis_results"), dict):
        export_bundle = dict(state["current_analysis_results"])
        export_bundle["context"] = _update_analysis_payload(
            dict(export_bundle.get("context") or {}),
            cluster_service,
            cluster_state,
        )
        export_bundle["result"] = _update_result_bundle(
            dict(export_bundle.get("result") or {}),
            cluster_service,
            cluster_state,
        )
        state["current_analysis_results"] = export_bundle


def apply_pending_cluster_name_changes(state: MutableMapping[str, Any], cluster_service: Any) -> int | None:
    """Apply pending cluster renames and sync dependent current-analysis labels."""

    cluster_state = state.get("cluster_state")
    if not cluster_state:
        return None
    pending_edits = dict(state.get("pending_cluster_name_edits") or {})
    if not pending_edits:
        return 0
    changed_count = 0
    for cluster_id, proposed_name in pending_edits.items():
        cluster_key = str(int(cluster_id))
        if cluster_key not in cluster_state.get("clusters", {}):
            continue
        cluster_node = cluster_state["clusters"][cluster_key]
        committed_name = str(proposed_name).strip() or f"Cluster {int(cluster_id)}"
        if str(cluster_node.get("name") or "").strip() == committed_name:
            continue
        cluster_node["name"] = committed_name
        changed_count += 1
    state["cluster_names"] = [
        cluster_service.get_cluster_display_name(active_cluster_id, cluster_state)
        for active_cluster_id in cluster_service.get_active_cluster_ids(cluster_state)
    ]
    state["pending_cluster_name_edits"] = {}
    sync_current_analysis_cluster_labels(state, cluster_service)
    return changed_count


__all__ = [
    "apply_cluster_state",
    "apply_pending_cluster_name_changes",
    "apply_visible_cluster_selection",
    "clear_cluster_spectra",
    "refresh_cluster_spectra",
    "restore_cluster_bundle_state",
    "sync_analysis_mask_from_clusters",
    "sync_current_analysis_cluster_labels",
    "update_pending_cluster_name",
    "update_pending_cluster_selection",
]
