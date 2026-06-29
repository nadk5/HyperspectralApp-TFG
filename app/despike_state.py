"""Application-service helpers for persisted despike workflow state."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import Any

from preprocess.despike import apply_correction_table_to_cube
from storage.despike_store import (
    load_project_despike_manifest,
    load_project_correction_table,
    load_project_spike_table,
    save_project_despike_state,
)


def _corrected_record_count(correction_df: Any) -> int:
    if correction_df is None:
        return 0
    if "corrected" not in getattr(correction_df, "columns", []):
        return int(len(correction_df))
    corrected = correction_df["corrected"].fillna(False).map(
        lambda value: (
            bool(value)
            if isinstance(value, bool)
            else str(value).strip().lower() in {"1", "true", "yes", "y"}
        )
    )
    return int(corrected.sum())


def build_corrected_cube_metadata(
    state: MutableMapping[str, Any],
    *,
    source: str,
    threshold: float,
) -> dict[str, Any]:
    """Build metadata for the current despike/correction state."""

    correction_df = state.get("correction_df")
    spike_df = state.get("spike_outlier_df")
    return {
        "schema_version": 2,
        "source": source,
        "method": "manchev_polynomial_reconstruction",
        "parameters": {
            "threshold": float(threshold),
            "max_degree": 5,
            "half_window": 5,
        },
        "correction_count": int(len(correction_df)) if correction_df is not None else 0,
        "corrected_record_count": _corrected_record_count(correction_df),
        "spike_count": int(len(spike_df)) if spike_df is not None else 0,
        "analysis_target_mode": state.get("analysis_target_mode"),
        "mask_selection_mode": state.get("mask_selection_mode"),
        "mask_name": state.get("current_mask_name"),
        "raw_file_path": state.get("raw_file_path"),
    }


def persist_project_despike_state(
    state: MutableMapping[str, Any],
    project_root: str,
    *,
    threshold: float,
    project_name: str | None = None,
    source: str = "project",
) -> dict[str, Any] | None:
    """Persist current spike/correction tables for a project, preserving warnings in state."""

    project_name = project_name or state.get("current_project")
    correction_df = state.get("correction_df")
    spike_df = state.get("spike_outlier_df")
    if not project_name or (correction_df is None and spike_df is None):
        return None

    metadata = build_corrected_cube_metadata(state, source=source, threshold=threshold)
    try:
        result = save_project_despike_state(
            project_root,
            project_name,
            correction_df,
            spike_df=spike_df,
            metadata=metadata,
        )
        state["corrected_cube_metadata"] = dict(result.get("metadata") or metadata)
        return result
    except Exception as exc:
        state["corrected_cube_metadata"] = dict(metadata)
        state["corrected_cube_metadata"]["persistence_warning"] = f"{type(exc).__name__}: {exc}"
        return {
            "warning": state["corrected_cube_metadata"]["persistence_warning"],
            "metadata": state["corrected_cube_metadata"],
        }


def restore_project_despike_state(
    state: MutableMapping[str, Any],
    project_root: str,
    project_name: str,
    *,
    set_active_cube_version: Callable[[str], str],
    update_spike_stats: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Restore saved project despike state and reconstruct the corrected cube when possible."""

    state["corrected_cube_data"] = None
    state["corrected_cube_metadata"] = None
    state["correction_df"] = None
    state["spike_outlier_df"] = None
    state["despike_persistence_metadata"] = None
    state["despike_saved_state"] = None
    try:
        saved_manifest = load_project_despike_manifest(project_root, project_name)
        if not saved_manifest:
            set_active_cube_version("raw")
            return {
                "loaded": False,
                "correction_count": 0,
                "spike_count": 0,
            }
        metadata = dict(saved_manifest.get("metadata") or {})
        state["despike_saved_state"] = {
            "metadata": metadata,
            "metadata_path": saved_manifest.get("metadata_path"),
            "spike_path": saved_manifest.get("spike_path"),
            "correction_path": saved_manifest.get("correction_path"),
            "has_spike_table": bool(saved_manifest.get("has_spike_table")),
            "has_correction_table": bool(saved_manifest.get("has_correction_table")),
            "spike_loaded": False,
        }
        state["corrected_cube_metadata"] = metadata
        state["despike_persistence_metadata"] = metadata
        correction_df = None
        if saved_manifest.get("has_correction_table"):
            correction_df = load_project_correction_table(project_root, project_name)
            state["correction_df"] = correction_df
            if correction_df is not None and len(correction_df) > 0:
                corrected_cube = apply_correction_table_to_cube(
                    state["cube_data"],
                    correction_df,
                )
                state["corrected_cube_data"] = corrected_cube
                set_active_cube_version("corrected")
            else:
                set_active_cube_version("raw")
        else:
            set_active_cube_version("raw")
        return {
            "loaded": bool(correction_df is not None and len(correction_df) > 0),
            "available": True,
            "correction_count": int(len(correction_df)) if correction_df is not None else int(metadata.get("correction_count") or 0),
            "spike_count": int(metadata.get("spike_count") or 0),
            "metadata": metadata,
        }
    except Exception as exc:
        set_active_cube_version("raw")
        return {
            "loaded": False,
            "correction_count": 0,
            "spike_count": 0,
            "warning": f"Saved corrected cube could not be reconstructed: {type(exc).__name__}: {exc}",
        }


def load_project_spike_diagnostics(
    state: MutableMapping[str, Any],
    project_root: str,
    project_name: str | None = None,
) -> dict[str, Any]:
    project_name = project_name or state.get("current_project")
    if not project_name:
        raise ValueError("Project name is empty.")

    spike_df = load_project_spike_table(project_root, project_name)
    if spike_df is None:
        raise FileNotFoundError("No saved spike diagnostics table is available for this project.")
    state["spike_outlier_df"] = spike_df
    state["prepare_started"] = True
    saved_state = dict(state.get("despike_saved_state") or {})
    saved_state["spike_loaded"] = True
    state["despike_saved_state"] = saved_state
    return {
        "loaded": True,
        "spike_df": spike_df,
        "spike_count": int(len(spike_df)),
        "metadata": saved_state.get("metadata") or state.get("despike_persistence_metadata") or {},
    }


__all__ = [
    "build_corrected_cube_metadata",
    "persist_project_despike_state",
    "load_project_spike_diagnostics",
    "restore_project_despike_state",
]
