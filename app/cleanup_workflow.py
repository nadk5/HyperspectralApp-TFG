"""Application-level helpers for spectral cleanup workflow state."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import MutableMapping, Sequence
from typing import Any

import numpy as np

from masks.active import INACTIVE_ORIGIN_LABEL, OVERLAP_ORIGIN_LABEL


def sync_cleanup_source_options(
    state: MutableMapping[str, Any],
    valid_values: Sequence[str],
) -> dict[str, Any]:
    """Sync cleanup source option state and report the selected widget value."""

    values = list(valid_values or [])
    if not values:
        state["cleanup_source_options_signature"] = tuple()
        state["spectral_cleanup_undo"] = None
        return {
            "selected_value": None,
            "undo_reset": True,
            "options_signature": tuple(),
        }

    options_signature = tuple(values)
    previous_signature = state.get("cleanup_source_options_signature")
    if previous_signature != options_signature:
        state["spectral_cleanup_undo"] = None
        selected_value = values[0]
        undo_reset = True
    else:
        cleanup_name = state.get("cleanup_source_mask_name")
        selected_value = cleanup_name if cleanup_name in values else values[0]
        undo_reset = False

    state["cleanup_source_mask_name"] = selected_value
    state["cleanup_source_options_signature"] = options_signature
    return {
        "selected_value": selected_value,
        "undo_reset": undo_reset,
        "options_signature": options_signature,
    }


def build_cleanup_source_signature(
    state: MutableMapping[str, Any],
    *,
    mode: str,
    cube: Any,
    active_mask: Any,
    uses_whole_image: bool,
    cleanup_source_name: str | None,
    cluster_state: Any = None,
    analysis_cluster_ids: Sequence[int] | None = None,
    active_cluster_ids: Sequence[int] | None = None,
) -> tuple[Any, ...]:
    """Build the cache signature for the current spectral cleanup source."""

    included_mask = state.get("included_wavelength_mask")
    included_mask = np.asarray(included_mask).astype(bool) if included_mask is not None else None
    exclusion_signature = (
        tuple(tuple(float(v) for v in pair) for pair in (state.get("excluded_wavelength_ranges") or [])),
        int(included_mask.sum()) if included_mask is not None else None,
        int(included_mask.size) if included_mask is not None else None,
    )

    if mode == "clusters":
        selected_ids = tuple(int(value) for value in (analysis_cluster_ids or []))
        selected_regions = tuple(str(value) for value in (state.get("cleanup_selected_cluster_regions") or []))
        return (
            "clusters",
            id(cube),
            id(state.get("cluster_label_map")),
            id(state.get("active_mask_origin_map")),
            tuple(int(value) for value in (active_cluster_ids or [])),
            selected_ids,
            selected_regions,
            state.get("spectra_mode"),
            exclusion_signature,
            state.get("current_cluster_artifact_id"),
        )

    if uses_whole_image:
        mask_signature = ("whole_image", tuple(cube.shape[1:]) if cube is not None else None)
    else:
        active_context = state.get("active_mask_context") or {}
        active_masks = dict(state.get("active_masks") or {})
        source_array = (active_masks.get(cleanup_source_name) or {}).get("mask_array")
        source_pixels = int(np.asarray(source_array).astype(bool).sum()) if source_array is not None else 0
        active_pixels = int(np.asarray(active_mask).astype(bool).sum()) if active_mask is not None else 0
        mask_signature = (
            id(state.get("base_mask")),
            state.get("current_mask_name"),
            active_pixels,
            id(source_array),
            source_pixels,
            state.get("mask_selection_mode"),
            tuple(active_context.get("active_mask_names") or []),
            cleanup_source_name,
        )
    return (
        "mask",
        id(cube),
        mask_signature,
        state.get("spectra_mode"),
        exclusion_signature,
    )


def clear_cleanup_working_state(
    state: MutableMapping[str, Any],
    *,
    cleanup_source_name: str | None = None,
) -> None:
    """Clear cleanup working state after the source or input mode changes."""

    if cleanup_source_name is not None:
        state["cleanup_source_mask_name"] = cleanup_source_name
    state["spectral_cleanup_state"] = None
    state["spectral_cleanup_undo"] = None


def _cleanup_region_value(source_label: int | None, cluster_id: int) -> str:
    if source_label is None:
        return f"cluster:{int(cluster_id)}"
    return f"source:{int(source_label)}:cluster:{int(cluster_id)}"


def parse_cleanup_region_value(value: Any) -> dict[str, int | None]:
    """Parse stable cleanup selector values into source/cluster identifiers."""

    text = str(value or "").strip()
    if text.startswith("cluster:"):
        return {"source_label": None, "cluster_id": int(text.split(":", 1)[1])}
    parts = text.split(":")
    if len(parts) == 4 and parts[0] == "source" and parts[2] == "cluster":
        return {"source_label": int(parts[1]), "cluster_id": int(parts[3])}
    raise ValueError(f"Invalid cleanup cluster selection: {text}")


def _source_label_name(source_label: int, active_mask_context: dict[str, Any] | None) -> str:
    if source_label == OVERLAP_ORIGIN_LABEL:
        return "Overlapping mask pixels"
    labels = {
        int(item.get("origin_label")): str(item.get("mask_name"))
        for item in ((active_mask_context or {}).get("origin_labels") or [])
        if item.get("origin_label") is not None
    }
    return labels.get(int(source_label), f"Mask {int(source_label)}")


def build_cleanup_cluster_region_options(
    state: MutableMapping[str, Any],
    *,
    cluster_state: Any = None,
    active_cluster_ids: Sequence[int] | None = None,
    cluster_name_provider=None,
) -> list[dict[str, Any]]:
    """Return stable cluster cleanup selector options with pixel counts."""

    label_map = state.get("cluster_label_map")
    if label_map is None:
        return []
    labels = np.asarray(label_map).astype(int)
    if labels.ndim != 2:
        return []
    active_ids = [int(value) for value in (active_cluster_ids or [])]
    if not active_ids:
        active_ids = sorted(int(value) for value in np.unique(labels[labels >= 0]))
    artifact_id = state.get("current_cluster_artifact_id") or "Active cluster artifact"
    origin_map = state.get("active_mask_origin_map")
    active_mask_context = state.get("active_mask_context") or {}
    options = []

    if origin_map is not None and np.asarray(origin_map).shape == labels.shape:
        origins = np.asarray(origin_map).astype(int)
        source_labels = [
            int(value)
            for value in sorted(np.unique(origins[labels >= 0]))
            if int(value) != INACTIVE_ORIGIN_LABEL
        ]
        for source_label in source_labels:
            source_name = _source_label_name(source_label, active_mask_context)
            source_mask = origins == int(source_label)
            for cluster_id in active_ids:
                pixel_count = int((source_mask & (labels == int(cluster_id))).sum())
                if pixel_count <= 0:
                    continue
                cluster_name = (
                    cluster_name_provider(cluster_id, cluster_state)
                    if cluster_name_provider
                    else f"Cluster {int(cluster_id)}"
                )
                value = _cleanup_region_value(source_label, cluster_id)
                options.append({
                    "value": value,
                    "label": f"{source_name} / {cluster_name} (id {int(cluster_id)}, {pixel_count:,} px)",
                    "source_label": int(source_label),
                    "source_mask": source_name,
                    "cluster_id": int(cluster_id),
                    "cluster_name": cluster_name,
                    "pixel_count": pixel_count,
                    "artifact_id": artifact_id,
                })
        return options

    for cluster_id in active_ids:
        pixel_count = int((labels == int(cluster_id)).sum())
        if pixel_count <= 0:
            continue
        cluster_name = (
            cluster_name_provider(cluster_id, cluster_state)
            if cluster_name_provider
            else f"Cluster {int(cluster_id)}"
        )
        value = _cleanup_region_value(None, cluster_id)
        options.append({
            "value": value,
            "label": f"{artifact_id} / {cluster_name} (id {int(cluster_id)}, {pixel_count:,} px)",
            "source_label": None,
            "source_mask": None,
            "cluster_id": int(cluster_id),
            "cluster_name": cluster_name,
            "pixel_count": pixel_count,
            "artifact_id": artifact_id,
        })
    return options


def sync_cleanup_cluster_region_selection(
    state: MutableMapping[str, Any],
    options: Sequence[dict[str, Any]],
) -> tuple[str, ...]:
    values = tuple(str(item["value"]) for item in (options or []))
    selected_raw = state.get("cleanup_selected_cluster_regions")
    if selected_raw is None:
        selected = values
    else:
        selected = tuple(
            str(value)
            for value in (selected_raw or [])
            if str(value) in values
        )
    state["cleanup_selected_cluster_regions"] = list(selected)
    return selected


def build_selected_cleanup_cluster_regions(
    state: MutableMapping[str, Any],
    *,
    cluster_state: Any = None,
    active_cluster_ids: Sequence[int] | None = None,
    cluster_name_provider=None,
) -> list[dict[str, Any]]:
    options = build_cleanup_cluster_region_options(
        state,
        cluster_state=cluster_state,
        active_cluster_ids=active_cluster_ids,
        cluster_name_provider=cluster_name_provider,
    )
    option_by_value = {str(item["value"]): item for item in options}
    selected_values = sync_cleanup_cluster_region_selection(state, options)
    regions = []
    for value in selected_values:
        option = option_by_value.get(str(value))
        if option is None:
            continue
        regions.append({
            "region_id": str(option["value"]),
            "source_label": option.get("source_label"),
            "source_mask": option.get("source_mask"),
            "cluster_id": int(option["cluster_id"]),
            "cluster_name": option.get("cluster_name") or f"Cluster {int(option['cluster_id'])}",
            "pixel_count": int(option.get("pixel_count", 0)),
            "artifact_id": option.get("artifact_id"),
        })
    return regions


def set_cleanup_source_name(state: MutableMapping[str, Any], source_name: str | None) -> None:
    state["cleanup_source_mask_name"] = source_name


def set_cleanup_state(state: MutableMapping[str, Any], cleanup_state: Any) -> Any:
    state["spectral_cleanup_state"] = cleanup_state
    return cleanup_state


def clear_undo_state(state: MutableMapping[str, Any]) -> None:
    state["spectral_cleanup_undo"] = None


def store_undo_state(
    state: MutableMapping[str, Any],
    cleanup_state: MutableMapping[str, Any],
    *,
    threshold_mode: str,
    threshold_value: float,
    timestamp: str,
) -> dict[str, Any]:
    """Store an undo snapshot for the current spectral cleanup step."""

    undo_state = {
        "mask_id": cleanup_state.get("source_mask_name") or cleanup_state.get("source_label"),
        "input_mode": cleanup_state.get("input_mode"),
        "previous_state": deepcopy(cleanup_state),
        "previous_settings": {
            "threshold_mode": threshold_mode,
            "threshold_value": float(threshold_value),
        },
        "timestamp": timestamp,
    }
    if cleanup_state.get("input_mode") == "mask":
        undo_state["previous_working_mask"] = np.asarray(cleanup_state.get("working_mask")).astype(bool).copy()
    elif cleanup_state.get("working_label_map") is not None:
        undo_state["previous_working_label_map"] = np.asarray(cleanup_state.get("working_label_map")).astype(int).copy()
    state["spectral_cleanup_undo"] = undo_state
    return undo_state


def apply_saved_cleanup_mask_state(state: MutableMapping[str, Any]) -> None:
    """Reset cleanup state after a saved cleaned mask becomes the active mask."""

    state["mask_selection_mode"] = "manual"
    state["spectral_cleanup_state"] = None
    state["spectral_cleanup_undo"] = None


def apply_saved_cluster_artifact_state(
    state: MutableMapping[str, Any],
    *,
    artifact_id: str,
) -> None:
    """Update live state after saving a cleaned cluster artifact."""

    state["current_cluster_artifact_id"] = artifact_id
    state["cluster_dirty"] = False


def is_preview_stale(
    cleanup_state: MutableMapping[str, Any] | None,
    *,
    threshold_mode: str,
    threshold_value: float,
) -> bool:
    """Return whether the stored cleanup preview no longer matches settings."""

    cleanup_state = cleanup_state or {}
    preview = cleanup_state.get("last_preview") or {}
    if not preview:
        return True
    expected = (
        cleanup_state.get("signature"),
        threshold_mode,
        float(threshold_value),
        int(cleanup_state.get("iteration_count", 0)),
    )
    return preview.get("preview_signature") != expected


def build_input_summary_html(
    state: MutableMapping[str, Any],
    *,
    mode: str,
    has_cluster_state: bool,
    cluster_state: Any = None,
    selected_cluster_ids: Sequence[int] | None = None,
    cleanup_source_name: str | None = None,
    cluster_name_provider=None,
    cluster_color_provider=None,
) -> str:
    """Build the spectral cleanup input summary without depending on widgets."""

    if mode == "clusters":
        if not has_cluster_state:
            return (
                "<b>Selected clusters:</b> none<br>"
                "<span style='color:#b23b3b;'>No active cluster artifact is loaded.</span>"
            )
        active_ids = [
            int(value)
            for value in ((cluster_state or {}).get("active_cluster_ids") or selected_cluster_ids or [])
        ]
        options = build_cleanup_cluster_region_options(
            state,
            cluster_state=cluster_state,
            active_cluster_ids=active_ids,
            cluster_name_provider=cluster_name_provider,
        )
        selected_values = sync_cleanup_cluster_region_selection(state, options)
        selected_lookup = {str(item["value"]): item for item in options}
        selected_options = [selected_lookup[value] for value in selected_values if value in selected_lookup]
        selected_masks = {
            item.get("source_mask") or item.get("artifact_id") or "Active artifact"
            for item in selected_options
        }
        selected_pixels = int(sum(int(item.get("pixel_count", 0)) for item in selected_options))
        if not selected_options:
            selected_html = "<span style='color:#b23b3b;'>No cleanup clusters selected.</span>"
        else:
            items = []
            for item in selected_options:
                cluster_id = int(item["cluster_id"])
                color = cluster_color_provider(cluster_id, cluster_state) if cluster_color_provider else None
                color = color or "#888888"
                name = str(item.get("cluster_name") or f"Cluster {cluster_id}")
                source = item.get("source_mask") or item.get("artifact_id") or "Active artifact"
                count = int(item.get("pixel_count", 0))
                items.append(
                    "<li>"
                    f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:{color};margin-right:6px;'></span>"
                    f"{source} / {name} (id {int(cluster_id)}, {count:,} px)"
                    "</li>"
                )
            selected_html = f"<ul style='margin:8px 0 0 18px;padding:0;'>{''.join(items)}</ul>"
        return (
            f"<b>Cleanup selection:</b> {len(selected_masks)} mask/artifact group(s), "
            f"{len(selected_options)} cluster region(s), {selected_pixels:,} pixels"
            f"{selected_html}"
        )

    active_masks = dict(state.get("active_masks") or {})
    if not active_masks:
        return "<span style='color:#b23b3b;'>Activate or save/select a mask before using spectral cleanup.</span>"
    source_mask = active_masks.get(cleanup_source_name) or {}
    source_array = source_mask.get("mask_array")
    selected_pixels = int(np.asarray(source_array).astype(bool).sum()) if source_array is not None else 0
    return (
        f"Selected mask: <b>{cleanup_source_name or 'Choose a mask'}</b>"
        f" &middot; Pixels: <b>{selected_pixels:,}</b>"
    )


def build_preview_summary_html(
    state: MutableMapping[str, Any],
    *,
    preview_stale: bool,
    cluster_state: Any = None,
    cluster_name_provider=None,
) -> str:
    """Build the spectral cleanup working-state summary without depending on widgets."""

    cleanup_state = state.get("spectral_cleanup_state")
    if not cleanup_state:
        return (
            "<div style='padding:8px 0;color:#555;'>"
            "<b>Working cleanup state</b><br>"
            "Preparing the spectral deviation view for the selected mask."
            "</div>"
        )
    preview = cleanup_state.get("last_preview")
    if not preview:
        return (
            "<div style='padding:8px 0;color:#555;'>"
            "<b>Working cleanup state</b><br>"
            f"Iterations applied: {int(cleanup_state.get('iteration_count', 0))}<br>"
            "Preparing the next cleanup step from the current cleaned working state."
            "</div>"
        )
    if preview_stale:
        return (
            "<div style='padding:8px 0;color:#8a5a00;'>"
            "<b>Refreshing cleanup view</b><br>"
            f"Iterations applied: {int(cleanup_state.get('iteration_count', 0))}<br>"
            "Threshold settings changed; the view will refresh automatically."
            "</div>"
        )

    threshold_mode = preview.get("threshold_mode")
    threshold_value = float(preview.get("threshold_value", 0.0))
    threshold_label = (
        f"Absolute distance > {threshold_value:.3g}"
        if threshold_mode == "absolute"
        else f"Remove top {threshold_value:.0f}% most deviant pixels"
    )
    header = (
        "<b>Current working state</b><br>"
        f"Iterations applied: {int(cleanup_state.get('iteration_count', 0))}<br>"
        f"Current working pixels: {int(cleanup_state.get('current_pixel_count', 0))}<br>"
        f"Threshold mode: {threshold_label}<br>"
        f"Pixels removed this step: {int(preview.get('step_removed_pixels', 0))}<br>"
        f"Pixels remaining after this step: {int(preview.get('step_kept_pixels', 0))}<br>"
        f"Percent removed in this step: {float(preview.get('step_percent_removed', 0.0)):.1f}%<br>"
        f"Total percent removed from original input: {float(preview.get('total_percent_removed', 0.0)):.1f}%<br>"
    )
    if cleanup_state.get("input_mode") == "clusters":
        rows = []
        for item in preview.get("summaries", []):
            cluster_id = int(item.get("cluster_id", item.get("region_id", 0)))
            cluster_name = (
                cluster_name_provider(cluster_id, cluster_state)
                if cluster_name_provider
                else f"Cluster {cluster_id}"
            )
            source = item.get("source_mask")
            label = f"{source} / {cluster_name}" if source else cluster_name
            rows.append(
                "<tr>"
                f"<td>{label}</td>"
                f"<td>{int(item.get('pixels_before', 0))}</td>"
                f"<td>{int(item.get('pixels_removed', 0))}</td>"
                f"<td>{int(item.get('pixels_kept', 0))}</td>"
                f"<td>{float(item.get('distance_min', 0.0) or 0.0):.3g}</td>"
                f"<td>{float(item.get('distance_median', 0.0) or 0.0):.3g}</td>"
                f"<td>{float(item.get('distance_p95', 0.0) or 0.0):.3g}</td>"
                f"<td>{float(item.get('distance_max', 0.0) or 0.0):.3g}</td>"
                "</tr>"
            )
        return (
            header +
            "<table style='width:100%;margin-top:8px;border-collapse:collapse;'>"
            "<thead><tr><th style='text-align:left;'>Cluster</th><th>Before</th><th>Removed</th><th>Kept</th><th>Min</th><th>Median</th><th>95th</th><th>Max</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    summary = (preview.get("summaries") or [{}])[0]
    return (
        header +
        f"Current distance min: {float(summary.get('distance_min', 0.0) or 0.0):.3g}<br>"
        f"Current distance median: {float(summary.get('distance_median', 0.0) or 0.0):.3g}<br>"
        f"Current distance 95th percentile: {float(summary.get('distance_p95', 0.0) or 0.0):.3g}<br>"
        f"Current distance max: {float(summary.get('distance_max', 0.0) or 0.0):.3g}"
    )
