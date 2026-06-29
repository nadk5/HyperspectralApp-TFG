"""Iterative spectral cleanup helpers for masks and cluster regions."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from clustering.algorithms import compute_cluster_mean_spectra, compute_cluster_mode_spectra
from preprocess.spectral_stats import euclidean_distance_from_reference, extract_masked_spectra, mean_spectrum


def _region_distance_summary(distances):
    finite = np.asarray(distances, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return {
            "distance_min": None,
            "distance_median": None,
            "distance_p95": None,
            "distance_max": None,
        }
    return {
        "distance_min": float(np.min(finite)),
        "distance_median": float(np.median(finite)),
        "distance_p95": float(np.percentile(finite, 95.0)),
        "distance_max": float(np.max(finite)),
    }


def _build_region_result(cube_data, region_mask):
    spectra = extract_masked_spectra(cube_data, region_mask)
    region_mean = mean_spectrum(spectra)
    distances = euclidean_distance_from_reference(spectra, region_mean)
    return {
        "mean_spectrum": region_mean,
        "distances": distances,
        "summary": {
            "pixels_before": int(np.asarray(region_mask).astype(bool).sum()),
            **_region_distance_summary(distances),
        },
    }


def _normalize_cluster_regions(selected_cluster_ids, selected_cluster_regions=None):
    if selected_cluster_regions:
        regions = []
        seen = set()
        for item in selected_cluster_regions:
            region = dict(item)
            cluster_id = int(region["cluster_id"])
            source_label = region.get("source_label")
            source_label = None if source_label is None else int(source_label)
            region_id = str(region.get("region_id") or (
                f"cluster:{cluster_id}" if source_label is None else f"source:{source_label}:cluster:{cluster_id}"
            ))
            if region_id in seen:
                continue
            seen.add(region_id)
            regions.append({
                **region,
                "region_id": region_id,
                "cluster_id": cluster_id,
                "source_label": source_label,
                "cluster_name": region.get("cluster_name") or f"Cluster {cluster_id}",
                "source_mask": region.get("source_mask"),
            })
        return regions
    return [
        {
            "region_id": f"cluster:{int(cluster_id)}",
            "cluster_id": int(cluster_id),
            "source_label": None,
            "source_mask": None,
            "cluster_name": f"Cluster {int(cluster_id)}",
        }
        for cluster_id in selected_cluster_ids
    ]


def _cluster_region_mask(working_label_map, region, origin_map=None):
    mask = np.asarray(working_label_map).astype(int) == int(region["cluster_id"])
    source_label = region.get("source_label")
    if source_label is not None:
        if origin_map is None:
            return np.zeros_like(mask, dtype=bool)
        origins = np.asarray(origin_map).astype(int)
        if origins.shape != mask.shape:
            return np.zeros_like(mask, dtype=bool)
        mask &= origins == int(source_label)
    return mask


def _selected_regions_mask(working_label_map, regions, origin_map=None):
    selected = np.zeros(np.asarray(working_label_map).shape, dtype=bool)
    for region in regions:
        selected |= _cluster_region_mask(working_label_map, region, origin_map=origin_map)
    return selected


def _select_removed_by_percentile(distances, remove_percent):
    distances = np.asarray(distances, dtype=np.float64).reshape(-1)
    finite_idx = np.flatnonzero(np.isfinite(distances))
    removed = np.zeros(distances.shape[0], dtype=bool)
    if remove_percent <= 0 or len(finite_idx) == 0:
        return removed, None
    remove_count = int(np.floor((float(remove_percent) / 100.0) * float(len(finite_idx))))
    if remove_count <= 0:
        return removed, None
    order = finite_idx[np.argsort(distances[finite_idx], kind="mergesort")]
    removed_idx = order[-remove_count:]
    removed[removed_idx] = True
    return removed, float(np.min(distances[removed_idx])) if len(removed_idx) > 0 else None


def _select_removed_by_absolute(distances, threshold_value):
    distances = np.asarray(distances, dtype=np.float64).reshape(-1)
    removed = np.zeros(distances.shape[0], dtype=bool)
    finite = np.isfinite(distances)
    removed[finite] = distances[finite] > float(threshold_value)
    return removed, float(threshold_value)


def _apply_threshold(distances, threshold_mode, threshold_value):
    if threshold_mode == "absolute":
        return _select_removed_by_absolute(distances, threshold_value)
    return _select_removed_by_percentile(distances, threshold_value)


def _build_cluster_maps(shape, working_label_map, selected_regions, cluster_results, origin_map=None):
    combined_map = np.full(shape, np.nan, dtype=np.float64)
    per_region_maps = {}
    for region in selected_regions:
        region_id = str(region["region_id"])
        region_mask = _cluster_region_mask(working_label_map, region, origin_map=origin_map)
        region_map = np.full(shape, np.nan, dtype=np.float64)
        result = cluster_results.get(region_id)
        if result is not None and region_mask.any():
            rows, cols = np.where(region_mask)
            region_map[rows, cols] = result["distances"]
            combined_map[rows, cols] = result["distances"]
        per_region_maps[region_id] = region_map
    return combined_map, per_region_maps


def initialize_cleanup_state_for_mask(
    cube_data,
    working_mask,
    *,
    dataset_signature,
    source_label,
):
    working_mask = np.asarray(working_mask).astype(bool)
    if not working_mask.any():
        raise ValueError("The selected cleanup region is empty.")
    return recompute_cleanup_state(
        {
            "signature": dataset_signature,
            "input_mode": "mask",
            "source_label": source_label,
            "original_mask": working_mask.copy(),
            "working_mask": working_mask.copy(),
            "original_pixel_count": int(working_mask.sum()),
            "iteration_count": 0,
            "threshold_mode": "absolute",
            "threshold_value": 0.0,
        },
        cube_data,
    )


def initialize_cleanup_state_for_clusters(
    cube_data,
    working_label_map,
    selected_cluster_ids,
    *,
    dataset_signature,
    source_label,
    cluster_info,
    active_cluster_ids,
    roi_mask,
    selected_cluster_regions=None,
    origin_map=None,
):
    label_map = np.asarray(working_label_map).astype(int)
    selected_ids = [int(v) for v in selected_cluster_ids]
    selected_regions = _normalize_cluster_regions(selected_ids, selected_cluster_regions)
    if len(selected_regions) == 0:
        raise ValueError("No selected clusters are available for spectral cleanup.")
    origin_map_arr = np.asarray(origin_map).astype(int) if origin_map is not None else None
    selected_mask = _selected_regions_mask(label_map, selected_regions, origin_map=origin_map_arr)
    if not selected_mask.any():
        raise ValueError("Selected clusters contain no pixels.")
    return recompute_cleanup_state(
        {
            "signature": dataset_signature,
            "input_mode": "clusters",
            "source_label": source_label,
            "original_label_map": label_map.copy(),
            "working_label_map": label_map.copy(),
            "selected_cluster_ids": selected_ids,
            "selected_cluster_regions": selected_regions,
            "cluster_info": deepcopy(cluster_info),
            "active_cluster_ids": [int(v) for v in active_cluster_ids],
            "roi_mask": np.asarray(roi_mask).astype(bool) if roi_mask is not None else None,
            "origin_map": origin_map_arr.copy() if origin_map_arr is not None else None,
            "original_pixel_count": int(selected_mask.sum()),
            "iteration_count": 0,
            "threshold_mode": "absolute",
            "threshold_value": 0.0,
        },
        cube_data,
    )


def recompute_cleanup_state(cleanup_state, cube_data):
    state = deepcopy(cleanup_state)
    state["last_preview"] = None
    if state["input_mode"] == "mask":
        working_mask = np.asarray(state["working_mask"]).astype(bool)
        region_result = _build_region_result(cube_data, working_mask)
        rows, cols = np.where(working_mask)
        deviation_map = np.full(working_mask.shape, np.nan, dtype=np.float64)
        deviation_map[rows, cols] = region_result["distances"]
        removed_total_mask = np.asarray(state["original_mask"]).astype(bool) & (~working_mask)
        state["current_pixel_count"] = int(working_mask.sum())
        state["removed_total_mask"] = removed_total_mask
        state["last_deviation"] = {
            "combined_map": deviation_map,
            "per_region_maps": {"mask": deviation_map},
            "region_results": {"mask": region_result},
            "region_order": ["mask"],
        }
        return state

    working_label_map = np.asarray(state["working_label_map"]).astype(int)
    selected_ids = [int(v) for v in state.get("selected_cluster_ids", [])]
    selected_regions = _normalize_cluster_regions(selected_ids, state.get("selected_cluster_regions"))
    origin_map = state.get("origin_map")
    origin_map = np.asarray(origin_map).astype(int) if origin_map is not None else None
    cluster_results = {}
    current_pixel_count = 0
    for region in selected_regions:
        region_mask = _cluster_region_mask(working_label_map, region, origin_map=origin_map)
        if region_mask.any():
            cluster_results[str(region["region_id"])] = _build_region_result(cube_data, region_mask)
            current_pixel_count += int(region_mask.sum())
    combined_map, per_region_maps = _build_cluster_maps(
        working_label_map.shape,
        working_label_map,
        selected_regions,
        cluster_results,
        origin_map=origin_map,
    )
    original_selected_mask = _selected_regions_mask(
        np.asarray(state["original_label_map"]).astype(int),
        selected_regions,
        origin_map=origin_map,
    )
    current_selected_mask = _selected_regions_mask(
        working_label_map,
        selected_regions,
        origin_map=origin_map,
    )
    state["current_pixel_count"] = current_pixel_count
    state["removed_total_mask"] = original_selected_mask & (~current_selected_mask)
    state["last_deviation"] = {
        "combined_map": combined_map,
        "per_region_maps": per_region_maps,
        "region_results": cluster_results,
        "region_order": [str(region["region_id"]) for region in selected_regions],
    }
    return state


def build_cleanup_step_preview(cleanup_state, *, threshold_mode, threshold_value):
    state = deepcopy(cleanup_state)
    state["threshold_mode"] = str(threshold_mode)
    state["threshold_value"] = float(threshold_value)
    deviation = state.get("last_deviation") or {}
    summaries = []
    step_removed_mask = np.zeros_like(state["removed_total_mask"], dtype=bool)

    if state["input_mode"] == "mask":
        region_result = deviation["region_results"]["mask"]
        working_mask = np.asarray(state["working_mask"]).astype(bool)
        removed_local, applied_threshold = _apply_threshold(
            region_result["distances"],
            threshold_mode,
            threshold_value,
        )
        rows, cols = np.where(working_mask)
        if removed_local.any():
            step_removed_mask[rows[removed_local], cols[removed_local]] = True
        pixels_before = int(working_mask.sum())
        pixels_removed = int(step_removed_mask.sum())
        summaries.append({
            "region_id": "mask",
            "region_label": "Active mask",
            "pixels_before": pixels_before,
            "pixels_removed": pixels_removed,
            "pixels_kept": pixels_before - pixels_removed,
            "percent_removed": float((pixels_removed / max(pixels_before, 1)) * 100.0),
            "threshold_applied": applied_threshold,
            **region_result["summary"],
        })
    else:
        working_label_map = np.asarray(state["working_label_map"]).astype(int)
        selected_regions = _normalize_cluster_regions(
            state.get("selected_cluster_ids", []),
            state.get("selected_cluster_regions"),
        )
        origin_map = state.get("origin_map")
        origin_map = np.asarray(origin_map).astype(int) if origin_map is not None else None
        for region in selected_regions:
            region_id = str(region["region_id"])
            cluster_id = int(region["cluster_id"])
            region_result = deviation["region_results"].get(region_id)
            region_mask = _cluster_region_mask(working_label_map, region, origin_map=origin_map)
            pixels_before = int(region_mask.sum())
            if region_result is None or pixels_before == 0:
                summaries.append({
                    "region_id": region_id,
                    "cluster_id": int(cluster_id),
                    "region_label": region.get("cluster_name") or f"Cluster {int(cluster_id)}",
                    "source_mask": region.get("source_mask"),
                    "pixels_before": 0,
                    "pixels_removed": 0,
                    "pixels_kept": 0,
                    "percent_removed": 0.0,
                    "threshold_applied": None,
                    "distance_min": None,
                    "distance_median": None,
                    "distance_p95": None,
                    "distance_max": None,
                })
                continue
            removed_local, applied_threshold = _apply_threshold(
                region_result["distances"],
                threshold_mode,
                threshold_value,
            )
            rows, cols = np.where(region_mask)
            if removed_local.any():
                step_removed_mask[rows[removed_local], cols[removed_local]] = True
            pixels_removed = int(removed_local.sum())
            summaries.append({
                "region_id": region_id,
                "cluster_id": int(cluster_id),
                "region_label": region.get("cluster_name") or f"Cluster {int(cluster_id)}",
                "source_mask": region.get("source_mask"),
                "pixels_before": pixels_before,
                "pixels_removed": pixels_removed,
                "pixels_kept": pixels_before - pixels_removed,
                "percent_removed": float((pixels_removed / max(pixels_before, 1)) * 100.0),
                "threshold_applied": applied_threshold,
                **region_result["summary"],
            })

    current_pixels = int(state["current_pixel_count"])
    step_removed = int(step_removed_mask.sum())
    total_removed_mask = np.asarray(state["removed_total_mask"]).astype(bool) | step_removed_mask
    preview = {
        "threshold_mode": str(threshold_mode),
        "threshold_value": float(threshold_value),
        "step_removed_mask": step_removed_mask,
        "current_kept_mask": (
            np.asarray(state["working_mask"]).astype(bool)
            if state["input_mode"] == "mask"
            else _selected_regions_mask(
                np.asarray(state["working_label_map"]).astype(int),
                _normalize_cluster_regions(state.get("selected_cluster_ids", []), state.get("selected_cluster_regions")),
                origin_map=np.asarray(state["origin_map"]).astype(int) if state.get("origin_map") is not None else None,
            )
        ),
        "total_removed_mask": total_removed_mask,
        "current_pixels": current_pixels,
        "step_removed_pixels": step_removed,
        "step_kept_pixels": current_pixels - step_removed,
        "step_percent_removed": float((step_removed / max(current_pixels, 1)) * 100.0),
        "total_removed_pixels": int(total_removed_mask.sum()),
        "total_percent_removed": float((int(total_removed_mask.sum()) / max(int(state["original_pixel_count"]), 1)) * 100.0),
        "summaries": summaries,
    }
    state["last_preview"] = preview
    return state


def apply_cleanup_step(cleanup_state, cube_data):
    state = deepcopy(cleanup_state)
    preview = state.get("last_preview") or {}
    step_removed_mask = np.asarray(preview.get("step_removed_mask")).astype(bool)
    if step_removed_mask.size == 0 or not step_removed_mask.any():
        return recompute_cleanup_state(state, cube_data)
    if state["input_mode"] == "mask":
        state["working_mask"] = np.asarray(state["working_mask"]).astype(bool) & (~step_removed_mask)
    else:
        label_map = np.asarray(state["working_label_map"]).astype(int).copy()
        label_map[step_removed_mask] = -1
        state["working_label_map"] = label_map
    state["iteration_count"] = int(state.get("iteration_count", 0)) + 1
    return recompute_cleanup_state(state, cube_data)


def reset_cleanup_state(cleanup_state, cube_data):
    state = deepcopy(cleanup_state)
    state["iteration_count"] = 0
    if state["input_mode"] == "mask":
        state["working_mask"] = np.asarray(state["original_mask"]).astype(bool).copy()
    else:
        state["working_label_map"] = np.asarray(state["original_label_map"]).astype(int).copy()
    return recompute_cleanup_state(state, cube_data)


def compute_cluster_cleanup_spectra(cube_data, cleaned_label_map, active_cluster_ids):
    active_ids = [int(v) for v in active_cluster_ids]
    if len(active_ids) == 0:
        return None, None
    return (
        compute_cluster_mean_spectra(cube_data, cleaned_label_map, active_ids),
        compute_cluster_mode_spectra(cube_data, cleaned_label_map, active_ids),
    )


def current_cleanup_mask(cleanup_state):
    if cleanup_state["input_mode"] == "mask":
        return np.asarray(cleanup_state["working_mask"]).astype(bool)
    label_map = np.asarray(cleanup_state["working_label_map"]).astype(int)
    roi_mask = cleanup_state.get("roi_mask")
    if roi_mask is not None:
        return np.asarray(roi_mask).astype(bool) & (label_map >= 0)
    return label_map >= 0


def build_cleaned_cluster_state(cluster_state, cleaned_label_map, *, operation_note=None, selected_cluster_ids=None):
    state = deepcopy(cluster_state or {})
    state["cluster_leaf_map"] = np.asarray(cleaned_label_map).astype(int)
    if operation_note:
        operations = [dict(item) for item in state.get("operations", [])]
        next_op_id = int(state.get("next_operation_id", 1))
        selected_ids = [int(value) for value in (selected_cluster_ids or state.get("analysis_cluster_ids", []))]
        operations.append({
            "id": f"op_{next_op_id}",
            "type": "spectral_cleanup",
            "source_cluster_ids": selected_ids,
            "output_cluster_ids": selected_ids,
            "notes": operation_note,
        })
        state["operations"] = operations
        state["next_operation_id"] = next_op_id + 1
    return state


def build_cleanup_deviation_viewer(*args, **kwargs):
    from ui.widgets.cleanup_viewer import build_cleanup_deviation_viewer as _build_cleanup_deviation_viewer

    return _build_cleanup_deviation_viewer(*args, **kwargs)



__all__ = [
    "apply_cleanup_step",
    "build_cleaned_cluster_state",
    "build_cleanup_deviation_viewer",
    "build_cleanup_step_preview",
    "compute_cluster_cleanup_spectra",
    "current_cleanup_mask",
    "initialize_cleanup_state_for_clusters",
    "initialize_cleanup_state_for_mask",
    "recompute_cleanup_state",
    "reset_cleanup_state",
]
