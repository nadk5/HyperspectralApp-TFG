"""State transitions for the iterative clustering workflow.

The UI should treat this module as the owner of cluster-state mutations.  This
keeps the distinction between hierarchical refinement and fresh subset
reclustering explicit and testable.
"""

import numpy as np

from .algorithms import cluster_roi_by_spectra
from .naming import (
    assign_available_colors,
    get_cluster_palette_color,
    initial_cluster_name,
    refined_cluster_name,
    subset_recluster_name,
)


def get_cluster_registry(cluster_state=None):
    return (cluster_state or {}).get("clusters", {})


def get_active_cluster_ids(cluster_state=None):
    state = cluster_state or {}
    return [int(v) for v in state.get("active_cluster_ids", [])]


def get_working_cluster_ids(cluster_state=None):
    state = cluster_state or {}
    working = state.get("working_cluster_ids")
    if working is None:
        return get_active_cluster_ids(state)
    return [int(v) for v in working]


def get_visible_cluster_ids(cluster_state=None):
    state = cluster_state or {}
    visible_ids = state.get("visible_cluster_ids")
    if visible_ids is None:
        return get_working_cluster_ids(state)
    return [int(v) for v in visible_ids]


def get_analysis_cluster_ids(cluster_state=None):
    state = cluster_state or {}
    analysis_ids = state.get("analysis_cluster_ids")
    if analysis_ids is None:
        return get_visible_cluster_ids(state)
    return [int(v) for v in analysis_ids]


def get_cluster_node(cluster_id, cluster_state=None):
    return get_cluster_registry(cluster_state).get(str(int(cluster_id)), {})


def get_cluster_display_name(cluster_id, cluster_state=None):
    node = get_cluster_node(cluster_id, cluster_state)
    return node.get("name") or f"Cluster {int(cluster_id)}"


def get_cluster_color(cluster_id, cluster_state=None):
    node = get_cluster_node(cluster_id, cluster_state)
    return node.get("color") or get_cluster_palette_color(int(cluster_id))


def get_cluster_colors(cluster_ids, cluster_state=None):
    return [get_cluster_color(cluster_id, cluster_state) for cluster_id in cluster_ids]


def _next_cluster_ids(cluster_state, count):
    start = int(cluster_state.get("next_cluster_id", 0))
    ids = list(range(start, start + int(count)))
    cluster_state["next_cluster_id"] = start + int(count)
    return ids


def _next_operation_id(cluster_state):
    op_id = int(cluster_state.get("next_operation_id", 1))
    cluster_state["next_operation_id"] = op_id + 1
    return f"op_{op_id}"


def get_cluster_operation_history(cluster_state=None):
    return list((cluster_state or {}).get("operations", []))


def get_cluster_counts_by_id(cluster_state=None):
    state = cluster_state or {}
    if not state:
        return {}
    label_map = np.asarray(state["cluster_leaf_map"])
    return {
        int(cluster_id): int((label_map == int(cluster_id)).sum())
        for cluster_id in get_active_cluster_ids(state)
    }


def _copy_cluster_state(cluster_state):
    new_state = dict(cluster_state)
    if "roi_mask" in new_state and new_state["roi_mask"] is not None:
        new_state["roi_mask"] = np.asarray(new_state["roi_mask"]).astype(bool).copy()
    if "cluster_leaf_map" in new_state and new_state["cluster_leaf_map"] is not None:
        new_state["cluster_leaf_map"] = np.asarray(new_state["cluster_leaf_map"]).astype(int).copy()
    new_state["clusters"] = {str(k): dict(v) for k, v in new_state.get("clusters", {}).items()}
    new_state["operations"] = [dict(op) for op in new_state.get("operations", [])]
    return new_state


def normalize_cluster_state(cluster_state):
    state = _copy_cluster_state(cluster_state)
    state["schema_version"] = int(state.get("schema_version", 2))
    state["clustering_method"] = str(state.get("clustering_method") or state.get("method") or "kmeans")
    state["normalize"] = bool(state.get("normalize", False))
    state["normalization_used"] = bool(state.get("normalization_used", state.get("normalize", False)))
    state["clustering_parameters"] = dict(state.get("clustering_parameters") or {})
    state["active_cluster_ids"] = [int(v) for v in state.get("active_cluster_ids", [])]
    active_set = set(state["active_cluster_ids"])
    state["working_cluster_ids"] = [
        int(v) for v in state.get("working_cluster_ids", state["active_cluster_ids"])
        if int(v) in active_set
    ]
    if not state["working_cluster_ids"]:
        state["working_cluster_ids"] = list(state["active_cluster_ids"])
    state["visible_cluster_ids"] = [
        int(v) for v in state.get("visible_cluster_ids", state["working_cluster_ids"])
        if int(v) in active_set
    ]
    state["analysis_cluster_ids"] = [
        int(v) for v in state.get("analysis_cluster_ids", state["visible_cluster_ids"])
        if int(v) in active_set
    ]
    state["subset_recluster_count"] = int(state.get("subset_recluster_count", 0))
    state["next_operation_id"] = int(state.get("next_operation_id", 1))
    state["next_cluster_id"] = int(state.get("next_cluster_id", 0))
    return state


def build_cluster_state_from_initial_result(cluster_result):
    label_map = np.asarray(cluster_result["cluster_label_map"]).astype(int)
    cluster_ids = [int(v) for v in cluster_result.get("cluster_ids", [])]
    cluster_mean_spectra = cluster_result.get("cluster_mean_spectra")
    metadata = dict(cluster_result.get("metadata") or {})
    clustering_method = str(metadata.get("clustering_method") or metadata.get("method") or "kmeans")
    clusters = {}
    initial_colors = {
        cluster_id: get_cluster_palette_color(idx)
        for idx, cluster_id in enumerate(cluster_ids)
    }
    for idx, cluster_id in enumerate(cluster_ids):
        clusters[str(cluster_id)] = {
            "id": int(cluster_id),
            "name": initial_cluster_name(idx),
            "color": initial_colors[cluster_id],
            "status": "active",
            "parent_id": None,
            "source_cluster_ids": [],
            "created_by_operation_id": "op_1",
            "creation_mode": "initial",
        }
    operation = {
        "id": "op_1",
        "type": "initial_cluster",
        "source_cluster_ids": [],
        "output_cluster_ids": cluster_ids,
        "n_clusters": int(metadata["n_clusters"]),
        "normalize": bool(metadata.get("normalize", False)),
        "normalization_used": bool(metadata.get("normalization_used", metadata.get("normalize", False))),
        "clustering_method": clustering_method,
        "backend": metadata.get("backend"),
        "notes": "Initial clustering on ROI",
    }
    return {
        "schema_version": 2,
        "roi_mask": np.asarray(cluster_result["roi_mask"]).astype(bool),
        "cluster_leaf_map": label_map,
        "clusters": clusters,
        "operations": [operation],
        "active_cluster_ids": cluster_ids,
        "working_cluster_ids": list(cluster_ids),
        "visible_cluster_ids": list(cluster_ids),
        "analysis_cluster_ids": list(cluster_result.get("selected_clusters") or cluster_ids),
        "next_cluster_id": int(max(cluster_ids) + 1) if cluster_ids else 1,
        "next_operation_id": 2,
        "subset_recluster_count": 0,
        "normalize": bool(metadata.get("normalize", False)),
        "normalization_used": bool(metadata.get("normalization_used", metadata.get("normalize", False))),
        "clustering_method": clustering_method,
        "clustering_parameters": metadata,
        "cluster_counts": [int(v) for v in cluster_result.get("cluster_counts", [])],
        "suggested_main_cluster": cluster_result.get("suggested_main_cluster"),
        "working_subset_source": "ROI",
        # Keep the first-pass mean spectra so the UI does not immediately
        # recompute them from the label map after a fresh clustering run.
        "precomputed_mean_spectra": (
            np.asarray(cluster_mean_spectra, dtype=np.float64)
            if cluster_mean_spectra is not None
            else None
        ),
    }


def apply_visible_clusters(cluster_state, checked_cluster_ids):
    state = normalize_cluster_state(cluster_state)
    checked = [
        cid for cid in get_active_cluster_ids(state)
        if cid in set(int(v) for v in checked_cluster_ids)
    ]
    state["visible_cluster_ids"] = list(checked)
    state["analysis_cluster_ids"] = list(checked)
    return state


def recluster_cluster_subset(
    cluster_state,
    cube_data,
    cluster_ids,
    n_clusters,
    normalize,
    mode,
    method=None,
    included_band_mask=None,
    wavelength_exclusion_metadata=None,
):
    # mode="refine": split exactly one active parent cluster into child clusters.
    # mode="recluster": pool one or more selected clusters and cluster that subset from zero.
    state = normalize_cluster_state(cluster_state)
    cluster_ids = [int(v) for v in cluster_ids]
    if len(cluster_ids) == 0:
        raise ValueError("Select at least one cluster first.")
    active_ids_before = get_active_cluster_ids(state)
    inactive_ids = [cid for cid in cluster_ids if cid not in active_ids_before]
    if inactive_ids:
        raise ValueError("Only active working-set clusters can be refined or re-clustered.")
    if mode == "refine" and len(cluster_ids) != 1:
        raise ValueError("Refine selected cluster requires exactly one cluster.")
    if mode not in {"refine", "recluster"}:
        raise ValueError("mode must be 'refine' or 'recluster'.")

    subset_mask = np.isin(state["cluster_leaf_map"], cluster_ids)
    if not subset_mask.any():
        raise ValueError("The selected clusters contain no pixels.")

    cluster_result = cluster_roi_by_spectra(
        cube_data,
        subset_mask,
        n_clusters=int(n_clusters),
        normalize=bool(normalize),
        random_state=0,
        max_iter=25,
        method=method or state.get("clustering_method") or "kmeans",
        included_band_mask=included_band_mask,
        wavelength_exclusion_metadata=wavelength_exclusion_metadata,
    )
    result_metadata = dict(cluster_result.get("metadata") or {})
    clustering_method = str(result_metadata.get("clustering_method") or result_metadata.get("method") or method or "kmeans")

    new_state = _copy_cluster_state(state)
    op_id = _next_operation_id(new_state)
    new_cluster_ids = _next_cluster_ids(new_state, int(cluster_result["metadata"]["n_clusters"]))
    source_names = [get_cluster_display_name(cid, state) for cid in cluster_ids]
    if mode == "refine":
        base_name = get_cluster_display_name(cluster_ids[0], state)
        subset_session = None
    else:
        subset_session = int(new_state.get("subset_recluster_count", 0)) + 1
        new_state["subset_recluster_count"] = subset_session

    for old_cluster_id in cluster_ids:
        node = dict(get_cluster_node(old_cluster_id, new_state))
        node["status"] = "superseded"
        new_state["clusters"][str(old_cluster_id)] = node

    local_label_map = np.asarray(cluster_result["cluster_label_map"])
    new_colors = assign_available_colors(new_state, new_cluster_ids, reusable_source_ids=cluster_ids)
    for local_idx, new_cluster_id in enumerate(new_cluster_ids):
        new_state["cluster_leaf_map"][local_label_map == local_idx] = int(new_cluster_id)
        cluster_name = (
            refined_cluster_name(base_name, local_idx)
            if mode == "refine"
            else subset_recluster_name(subset_session, local_idx)
        )
        new_state["clusters"][str(new_cluster_id)] = {
            "id": int(new_cluster_id),
            "name": cluster_name,
            "color": new_colors[int(new_cluster_id)],
            "status": "active",
            "parent_id": int(cluster_ids[0]) if mode == "refine" else None,
            "source_cluster_ids": list(cluster_ids),
            "created_by_operation_id": op_id,
            "creation_mode": "refine" if mode == "refine" else "recluster_subset",
        }

    active_ids = [cid for cid in active_ids_before if cid not in cluster_ids] + new_cluster_ids
    new_state["active_cluster_ids"] = active_ids

    prior_visible = set(get_visible_cluster_ids(state))
    new_visible = [cid for cid in get_visible_cluster_ids(state) if cid not in cluster_ids]
    if any(cid in prior_visible for cid in cluster_ids):
        new_visible.extend(new_cluster_ids)

    new_state["working_cluster_ids"] = list(active_ids)
    new_state["visible_cluster_ids"] = sorted(
        set(new_visible),
        key=lambda value: active_ids.index(value) if value in active_ids else 10**9,
    )
    new_state["analysis_cluster_ids"] = list(new_state["visible_cluster_ids"])
    new_state["cluster_counts"] = [int(v) for v in cluster_result.get("cluster_counts", [])]
    new_state["clustering_method"] = clustering_method
    new_state["normalize"] = bool(result_metadata.get("normalize", normalize))
    new_state["normalization_used"] = bool(result_metadata.get("normalization_used", result_metadata.get("normalize", normalize)))
    new_state["clustering_parameters"] = result_metadata
    new_state["suggested_main_cluster"] = (
        new_cluster_ids[int(cluster_result.get("suggested_main_cluster", 0))]
        if new_cluster_ids else None
    )
    new_state["working_subset_source"] = (
        f"Refined {get_cluster_display_name(cluster_ids[0], state)}"
        if mode == "refine"
        else f"Fresh re-cluster of: {', '.join(source_names)}"
    )
    output_names = [get_cluster_display_name(cid, new_state) for cid in new_cluster_ids]
    new_state["operations"].append({
        "id": op_id,
        "type": "refine_cluster" if mode == "refine" else "recluster_subset",
        "source_cluster_ids": list(cluster_ids),
        "output_cluster_ids": list(new_cluster_ids),
        "n_clusters": int(result_metadata["n_clusters"]),
        "normalize": bool(result_metadata.get("normalize", normalize)),
        "normalization_used": bool(result_metadata.get("normalization_used", result_metadata.get("normalize", normalize))),
        "clustering_method": clustering_method,
        "backend": result_metadata.get("backend"),
        "notes": (
            f"Refined {source_names[0]} into {', '.join(output_names)}"
            if mode == "refine"
            else f"Re-clustered pooled subset {{{', '.join(source_names)}}} from scratch into {', '.join(output_names)}"
        ),
    })
    return new_state


def discard_unchecked_clusters(cluster_state):
    state = normalize_cluster_state(cluster_state)
    active_ids = get_active_cluster_ids(state)
    visible_ids = get_visible_cluster_ids(state)
    visible_set = set(visible_ids)
    cluster_ids = [cid for cid in active_ids if cid not in visible_set]
    if len(cluster_ids) == 0:
        raise ValueError("No unchecked clusters to delete. Untick unwanted clusters first.")
    for cluster_id in cluster_ids:
        node = dict(get_cluster_node(cluster_id, state))
        node["status"] = "deleted"
        state["clusters"][str(cluster_id)] = node
    remaining_active = [cid for cid in active_ids if cid not in set(cluster_ids)]
    state["active_cluster_ids"] = remaining_active
    state["working_cluster_ids"] = list(remaining_active)
    state["visible_cluster_ids"] = [cid for cid in visible_ids if cid in set(remaining_active)]
    state["analysis_cluster_ids"] = list(state["visible_cluster_ids"])
    op_id = _next_operation_id(state)
    state.setdefault("operations", []).append({
        "id": op_id,
        "type": "delete_unchecked_clusters",
        "source_cluster_ids": list(cluster_ids),
        "output_cluster_ids": [],
        "n_clusters": None,
        "normalize": None,
        "notes": f"Deleted unchecked clusters from working set: {', '.join(get_cluster_display_name(cid, state) for cid in cluster_ids)}",
    })
    state["working_subset_source"] = "Deleted unchecked clusters"
    return state, cluster_ids


def delete_unchecked_clusters(cluster_state, checked_cluster_ids):
    state = normalize_cluster_state(cluster_state)
    active_ids = get_active_cluster_ids(state)
    checked_set = set(int(v) for v in (checked_cluster_ids or []))
    cluster_ids = [cid for cid in active_ids if cid not in checked_set]
    if len(cluster_ids) == 0:
        raise ValueError("No unchecked clusters to delete. Untick unwanted clusters first.")
    for cluster_id in cluster_ids:
        node = dict(get_cluster_node(cluster_id, state))
        node["status"] = "deleted"
        state["clusters"][str(cluster_id)] = node
    removed_ids = set(cluster_ids)
    remaining_active = [cid for cid in active_ids if cid not in removed_ids]
    state["active_cluster_ids"] = remaining_active
    state["working_cluster_ids"] = list(remaining_active)
    state["visible_cluster_ids"] = [cid for cid in remaining_active if cid in checked_set]
    state["analysis_cluster_ids"] = list(state["visible_cluster_ids"])
    op_id = _next_operation_id(state)
    state.setdefault("operations", []).append({
        "id": op_id,
        "type": "delete_unchecked_clusters",
        "source_cluster_ids": list(cluster_ids),
        "output_cluster_ids": [],
        "n_clusters": None,
        "normalize": None,
        "notes": f"Deleted unchecked clusters from working set: {', '.join(get_cluster_display_name(cid, state) for cid in cluster_ids)}",
    })
    state["working_subset_source"] = "Deleted unchecked clusters"
    return state, cluster_ids


def merge_clusters(cluster_state, cluster_ids, merged_name=None):
    state = normalize_cluster_state(cluster_state)
    active_ids = get_active_cluster_ids(state)
    selected = []
    seen = set()
    for cluster_id in cluster_ids or []:
        cid = int(cluster_id)
        if cid in seen:
            continue
        seen.add(cid)
        if cid in active_ids:
            selected.append(cid)
    if len(selected) < 2:
        raise ValueError("Select at least two checked clusters to merge.")

    target_id = selected[0]
    absorbed_ids = selected[1:]
    merged_pixels = np.isin(state["cluster_leaf_map"], selected)
    state["cluster_leaf_map"][merged_pixels] = int(target_id)

    for cluster_id in absorbed_ids:
        node = dict(get_cluster_node(cluster_id, state))
        node["status"] = "merged"
        node["merged_into"] = int(target_id)
        state["clusters"][str(cluster_id)] = node

    target_node = dict(get_cluster_node(target_id, state))
    if merged_name is None:
        source_names = [get_cluster_display_name(cid, state) for cid in selected]
        merged_name = " + ".join(source_names)
    target_node["name"] = str(merged_name).strip() or target_node.get("name") or f"Cluster {target_id}"
    target_node["status"] = "active"
    target_node["source_cluster_ids"] = list(selected)
    state["clusters"][str(target_id)] = target_node

    absorbed_set = set(absorbed_ids)
    state["active_cluster_ids"] = [cid for cid in active_ids if cid not in absorbed_set]
    state["working_cluster_ids"] = [cid for cid in get_working_cluster_ids(state) if cid not in absorbed_set]
    state["visible_cluster_ids"] = [cid for cid in get_visible_cluster_ids(state) if cid not in absorbed_set]
    if target_id not in state["visible_cluster_ids"]:
        state["visible_cluster_ids"].append(target_id)
    state["analysis_cluster_ids"] = [cid for cid in get_analysis_cluster_ids(state) if cid not in absorbed_set]
    if target_id not in state["analysis_cluster_ids"]:
        state["analysis_cluster_ids"].append(target_id)

    op_id = _next_operation_id(state)
    state.setdefault("operations", []).append({
        "id": op_id,
        "type": "merge_clusters",
        "source_cluster_ids": list(selected),
        "output_cluster_ids": [int(target_id)],
        "n_clusters": 1,
        "normalize": None,
        "notes": f"Merged checked clusters into {get_cluster_display_name(target_id, state)}",
    })
    state["working_subset_source"] = f"Merged clusters into {get_cluster_display_name(target_id, state)}"
    return state, target_id, absorbed_ids


def set_working_subset(cluster_state, cluster_ids):
    state = normalize_cluster_state(cluster_state)
    active_ids = set(get_active_cluster_ids(state))
    chosen = [int(cid) for cid in cluster_ids if int(cid) in active_ids]
    if len(chosen) == 0:
        raise ValueError("Select one or more active clusters first.")
    state["working_cluster_ids"] = chosen
    state["working_subset_source"] = f"Selected subset: {', '.join(get_cluster_display_name(cid, state) for cid in chosen)}"
    op_id = _next_operation_id(state)
    state.setdefault("operations", []).append({
        "id": op_id,
        "type": "set_working_subset",
        "source_cluster_ids": list(chosen),
        "output_cluster_ids": [],
        "n_clusters": None,
        "normalize": None,
        "notes": f"Set working subset to {{{', '.join(get_cluster_display_name(cid, state) for cid in chosen)}}}",
    })
    return state


def reset_working_subset(cluster_state):
    state = normalize_cluster_state(cluster_state)
    active_ids = get_active_cluster_ids(state)
    state["working_cluster_ids"] = active_ids
    state["visible_cluster_ids"] = active_ids
    state["analysis_cluster_ids"] = active_ids
    state["working_subset_source"] = "ROI"
    op_id = _next_operation_id(state)
    state.setdefault("operations", []).append({
        "id": op_id,
        "type": "reset_working_subset",
        "source_cluster_ids": [],
        "output_cluster_ids": [],
        "n_clusters": None,
        "normalize": None,
        "notes": "Reset working subset to full ROI",
    })
    return state


__all__ = [
    "apply_visible_clusters",
    "build_cluster_state_from_initial_result",
    "delete_unchecked_clusters",
    "discard_unchecked_clusters",
    "get_active_cluster_ids",
    "get_analysis_cluster_ids",
    "get_cluster_color",
    "get_cluster_colors",
    "get_cluster_counts_by_id",
    "get_cluster_display_name",
    "get_cluster_node",
    "get_cluster_operation_history",
    "get_cluster_registry",
    "get_visible_cluster_ids",
    "get_working_cluster_ids",
    "merge_clusters",
    "normalize_cluster_state",
    "recluster_cluster_subset",
    "reset_working_subset",
    "set_working_subset",
]
