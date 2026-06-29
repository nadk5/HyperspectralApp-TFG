"""Application-level helpers for assembling analysis inputs."""

from collections.abc import Callable

from masks.geometry import build_area_definition, build_cluster_area_definition


def _has_cluster_area_state(state):
    return (
        state.get("cluster_state") is not None
        and state.get("roi_mask") is not None
        and state.get("cluster_label_map") is not None
    )


def _analysis_cluster_ids(state, cluster_service, cluster_state):
    if not cluster_state:
        return [int(value) for value in state.get("analysis_cluster_ids", [])]
    return cluster_service.get_analysis_cluster_ids(cluster_state)


def build_current_area_definition(
    state,
    cluster_service,
    *,
    mask,
    area_mode,
    orientation,
    n_regions,
    cluster_scope=None,
):
    """Build the current analysis area definition without depending on UI widgets."""

    if mask is None:
        raise ValueError("No analysis area is available.")

    if area_mode == "selected_clusters":
        if not _has_cluster_area_state(state):
            raise ValueError("Selected clustering regions require an active clustering artifact.")

        cluster_state = state.get("cluster_state") or {}
        selected_cluster_ids = _analysis_cluster_ids(state, cluster_service, cluster_state)
        if not selected_cluster_ids:
            raise ValueError("No clusters are selected for analysis. Check one or more clusters in Clustering first.")

        active_cluster_ids = cluster_service.get_active_cluster_ids(cluster_state)
        cluster_names = {
            int(cluster_id): cluster_service.get_cluster_display_name(cluster_id, cluster_state)
            for cluster_id in active_cluster_ids
        }
        cluster_colors = {
            int(cluster_id): cluster_service.get_cluster_color(cluster_id, cluster_state)
            for cluster_id in active_cluster_ids
        }
        cluster_pixel_counts = {
            int(cluster_id): int(state.get("cluster_counts_by_id", {}).get(int(cluster_id), 0))
            for cluster_id in selected_cluster_ids
        }
        resolved_scope = cluster_scope or {"source_scope": "whole_image", "source_name": None}
        return build_cluster_area_definition(
            analysis_mask=mask,
            cluster_label_map=state["cluster_label_map"],
            selected_clusters=selected_cluster_ids,
            cluster_names=cluster_names,
            cluster_colors=cluster_colors,
            cluster_pixel_counts=cluster_pixel_counts,
            source_artifact_id=state.get("current_cluster_artifact_id"),
            source_scope=resolved_scope.get("source_scope"),
            source_name=resolved_scope.get("source_name"),
        )

    return build_area_definition(
        mask=mask,
        mode=area_mode,
        orientation=orientation,
        n_regions=n_regions,
    )


def build_area_definition_for_current_selection(
    state,
    cluster_service,
    *,
    mask,
    area_mode,
    orientation,
    n_regions,
    cluster_scope_provider: Callable[[], dict | None] | None = None,
):
    """Build an analysis area from the current UI selection values.

    The UI supplies primitive control values. This adapter owns the rule that
    cluster-source metadata only applies to selected-cluster analysis mode.
    """

    cluster_scope = None
    if area_mode == "selected_clusters" and cluster_scope_provider is not None:
        cluster_scope = cluster_scope_provider()
    return build_current_area_definition(
        state,
        cluster_service,
        mask=mask,
        area_mode=area_mode,
        orientation=orientation,
        n_regions=n_regions,
        cluster_scope=cluster_scope,
    )
