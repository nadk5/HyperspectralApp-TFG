"""Adapters between ``APP_STATE`` dictionaries and typed core models."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from .models import (
    AnalysisResult,
    AppStateSnapshot,
    ClusterState,
    DatasetState,
    DespikeState,
    MaskObject,
    PreparedInput,
)


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _tuple_of_ints(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    return tuple(int(v) for v in value)


def app_state_to_dataset_state(app_state: MutableMapping[str, Any]) -> DatasetState:
    """Extract loaded dataset information from the shared state dict."""

    return DatasetState(
        cube_data=app_state.get("cube_data"),
        corrected_cube_data=app_state.get("corrected_cube_data"),
        waves=app_state.get("waves"),
        false_rgb=app_state.get("false_rgb"),
        raw_file_path=app_state.get("raw_file_path"),
        project_name=app_state.get("current_project"),
        spectra_mode=app_state.get("spectra_mode", "raw"),
    )


def app_state_to_mask_object(app_state: MutableMapping[str, Any]) -> MaskObject:
    """Extract the current active/base mask as a reusable mask object."""

    target_mode = "whole_image" if app_state.get("base_mask") is None else "mask"
    return MaskObject(
        name=app_state.get("current_mask_name"),
        project_name=app_state.get("current_project"),
        mask=app_state.get("base_mask"),
        mode=app_state.get("active_mask_mode", "original"),
        source=app_state.get("mask_selection_mode", "manual"),
        is_dirty=bool(app_state.get("mask_dirty", False)),
        provenance={"analysis_target_mode": target_mode},
    )


def app_state_to_cluster_state(app_state: MutableMapping[str, Any]) -> ClusterState:
    """Extract clustering state without mutating the shared dictionary."""

    existing = app_state.get("cluster_state") or {}
    metadata = app_state.get("cluster_metadata") or existing.get("metadata") or {}
    names = app_state.get("cluster_names") or existing.get("names") or {}
    colors = existing.get("colors") or existing.get("cluster_colors") or {}
    history = existing.get("history") or ()
    return ClusterState(
        label_map=_first_present(app_state.get("cluster_label_map"), existing.get("label_map")),
        roi_mask=_first_present(app_state.get("roi_mask"), existing.get("roi_mask")),
        metadata=metadata,
        names={int(k): v for k, v in dict(names).items()},
        colors={int(k): v for k, v in dict(colors).items()},
        selected_ids=_tuple_of_ints(app_state.get("cluster_selection_ids")),
        visible_ids=_tuple_of_ints(app_state.get("visible_cluster_ids")),
        analysis_ids=_tuple_of_ints(app_state.get("analysis_cluster_ids")),
        history=tuple(history),
        mean_spectra=app_state.get("cluster_mean_spectra"),
        mode_spectra=app_state.get("cluster_mode_spectra"),
    )


def app_state_to_prepared_input(app_state: MutableMapping[str, Any]) -> PreparedInput:
    """Extract the currently selected analysis/preparation input."""

    target_mode = "whole_image" if app_state.get("base_mask") is None else "mask"
    cube = (
        app_state.get("corrected_cube_data")
        if app_state.get("spectra_mode") == "corrected" and app_state.get("corrected_cube_data") is not None
        else app_state.get("cube_data")
    )
    mask = _first_present(app_state.get("full_mask"), app_state.get("base_mask"))
    return PreparedInput(
        cube_data=cube,
        mask=mask,
        spectra_source=app_state.get("spectra_mode", "raw"),
        target_mode=target_mode,
        mask_name=app_state.get("current_mask_name"),
        cluster_ids=_tuple_of_ints(app_state.get("analysis_cluster_ids")),
        description=app_state.get("last_action"),
        provenance={
            "mask_selection_mode": app_state.get("mask_selection_mode"),
            "active_mask_mode": app_state.get("active_mask_mode"),
        },
    )


def app_state_to_despike_state(app_state: MutableMapping[str, Any]) -> DespikeState:
    """Extract spike/despike state from the shared dictionary."""

    return DespikeState(
        spike_outlier_df=app_state.get("spike_outlier_df"),
        correction_df=app_state.get("correction_df"),
        robust_z=app_state.get("robust_z"),
        corrected_cube_data=app_state.get("corrected_cube_data"),
        parameters={
            "spectra_mode": app_state.get("spectra_mode"),
            "last_prepare_result": app_state.get("last_prepare_result"),
        },
    )


def app_state_to_analysis_result(app_state: MutableMapping[str, Any]) -> AnalysisResult:
    """Extract current analysis result and saved artifact references."""

    return AnalysisResult(
        run_id=app_state.get("current_analysis_run_id"),
        result=app_state.get("current_analysis_result") or {},
        context=app_state.get("current_analysis_context") or {},
        saved_dir=app_state.get("current_analysis_saved_dir"),
        report_path=app_state.get("current_analysis_report_path"),
        is_saved=bool(app_state.get("current_analysis_saved", False)),
    )


def app_state_snapshot(app_state: MutableMapping[str, Any]) -> AppStateSnapshot:
    """Build a read-only conceptual snapshot of the current app state."""

    return AppStateSnapshot(
        dataset=app_state_to_dataset_state(app_state),
        active_mask=app_state_to_mask_object(app_state),
        prepared_input=app_state_to_prepared_input(app_state),
        despike=app_state_to_despike_state(app_state),
        clustering=app_state_to_cluster_state(app_state),
        analysis=app_state_to_analysis_result(app_state),
        workflow_mode=app_state.get("workflow_mode", "new"),
        review_item_kind=app_state.get("review_item_kind"),
    )


def apply_cluster_state_to_app_state(
    app_state: MutableMapping[str, Any],
    cluster_state: ClusterState,
) -> None:
    """Write a typed cluster state back to the app-state cluster fields.

    This adapter preserves the current key layout so existing callbacks can keep
    running while clustering internals stay centralized in services.
    """

    app_state["roi_mask"] = cluster_state.roi_mask
    app_state["cluster_label_map"] = cluster_state.label_map
    app_state["cluster_metadata"] = dict(cluster_state.metadata)
    app_state["cluster_names"] = dict(cluster_state.names)
    app_state["cluster_selection_ids"] = list(cluster_state.selected_ids)
    app_state["visible_cluster_ids"] = list(cluster_state.visible_ids)
    app_state["analysis_cluster_ids"] = list(cluster_state.analysis_ids)
    app_state["cluster_mean_spectra"] = cluster_state.mean_spectra
    app_state["cluster_mode_spectra"] = cluster_state.mode_spectra
    cluster_state_payload = dict(app_state.get("cluster_state") or {})
    cluster_state_payload.update(
        {
            "label_map": cluster_state.label_map,
            "roi_mask": cluster_state.roi_mask,
            "metadata": dict(cluster_state.metadata),
            "names": dict(cluster_state.names),
            "colors": dict(cluster_state.colors),
            "history": list(cluster_state.history),
        }
    )
    app_state["cluster_state"] = cluster_state_payload
