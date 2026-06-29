"""Project-scoped despike persistence using lightweight spike state tables."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd

from .project_paths import get_despike_root, get_new_york_timestamp, json_ready


CORRECTION_TABLE_FILENAME = "latest_corrections.csv"
SPIKE_TABLE_FILENAME = "latest_spikes.csv"
DESPIKE_METADATA_FILENAME = "latest_metadata.json"


def _despike_paths(project_root: str, project_name: str) -> tuple[str, str, str, str]:
    despike_root = get_despike_root(project_root, project_name)
    return (
        despike_root,
        os.path.join(despike_root, CORRECTION_TABLE_FILENAME),
        os.path.join(despike_root, SPIKE_TABLE_FILENAME),
        os.path.join(despike_root, DESPIKE_METADATA_FILENAME),
    )


def _read_optional_csv(path: str):
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _series_to_bool(series):
    if series.dtype == bool:
        return series.fillna(False)
    return series.fillna(False).map(
        lambda value: (
            bool(value)
            if isinstance(value, bool)
            else str(value).strip().lower() in {"1", "true", "yes", "y"}
        )
    )


def _spike_state_table(spike_df=None, correction_df=None, *, metadata: dict[str, Any] | None = None):
    """Build the saved spike-state table without mutating live dataframes."""
    metadata = metadata or {}
    if spike_df is not None:
        table = spike_df.copy()
    elif correction_df is not None:
        table = correction_df.copy()
        rename_map = {
            "band_index": "worst_band_index",
            "wavelength_nm": "worst_wavelength_nm",
            "original_value_DN": "pixel_value_DN",
            "delta_DN": "spike_amplitude_DN",
        }
        table = table.rename(columns={src: dst for src, dst in rename_map.items() if src in table.columns})
    else:
        return None

    table = table.reset_index(drop=True)
    table["spike_status"] = "detected"

    if correction_df is not None and len(correction_df) > 0:
        corr = correction_df.copy()
        required = {"row", "col", "band_index"}
        if required.issubset(corr.columns) and {"row", "col", "worst_band_index"}.issubset(table.columns):
            keep_cols = [
                col for col in [
                    "row",
                    "col",
                    "band_index",
                    "wavelength_nm",
                    "original_value_DN",
                    "corrected_value_DN",
                    "delta_DN",
                    "poly_degree",
                    "bic",
                    "corrected",
                ]
                if col in corr.columns
            ]
            corr = corr[keep_cols].rename(columns={
                "band_index": "worst_band_index",
                "wavelength_nm": "correction_wavelength_nm",
            })
            merged = table.merge(
                corr,
                how="left",
                on=["row", "col", "worst_band_index"],
                suffixes=("", "_correction"),
            )
            if "corrected" in merged.columns:
                corrected = _series_to_bool(merged["corrected"])
                matched = merged["corrected"].notna()
                merged.loc[matched & corrected, "spike_status"] = "corrected"
                merged.loc[matched & ~corrected, "spike_status"] = "correction_failed"
            table = merged

    parameters = metadata.get("parameters") or {}
    threshold = parameters.get("threshold")
    max_degree = parameters.get("max_degree")
    half_window = parameters.get("half_window")
    config_parts = []
    if threshold is not None:
        config_parts.append(f"threshold={threshold}")
    if max_degree is not None:
        config_parts.append(f"max_degree={max_degree}")
    if half_window is not None:
        config_parts.append(f"half_window={half_window}")
    table["method"] = metadata.get("method", "manchev_polynomial_reconstruction")
    table["state_saved_at"] = metadata.get("saved_at") or get_new_york_timestamp()
    table["run_config_id"] = metadata.get("run_config_id") or "|".join(config_parts)
    return table


def save_project_despike_state(
    project_root: str,
    project_name: str,
    correction_df=None,
    *,
    spike_df=None,
    metadata: dict[str, Any] | None = None,
):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    if correction_df is None and spike_df is None:
        raise ValueError("At least one of correction_df or spike_df must not be None.")

    project_name = str(project_name).strip()
    despike_root, correction_path, spike_path, metadata_path = _despike_paths(project_root, project_name)
    os.makedirs(despike_root, exist_ok=True)

    metadata_doc = dict(json_ready(metadata or {}))
    metadata_doc["schema_version"] = max(int(metadata_doc.get("schema_version", 0) or 0), 2)
    metadata_doc.setdefault("saved_at", get_new_york_timestamp())
    metadata_doc["project_name"] = project_name

    correction_table = None
    if correction_df is not None:
        correction_table = correction_df.copy()
        correction_table.to_csv(correction_path, index=False)
        metadata_doc["correction_table_path"] = os.path.basename(correction_path)
        metadata_doc["correction_count"] = int(len(correction_table))
        metadata_doc["corrected_record_count"] = (
            int(_series_to_bool(correction_table["corrected"]).sum())
            if "corrected" in correction_table.columns
            else int(len(correction_table))
        )
    else:
        metadata_doc["correction_count"] = 0
        metadata_doc["corrected_record_count"] = 0

    spike_table = _spike_state_table(spike_df, correction_table, metadata=metadata_doc)
    if spike_table is not None:
        spike_table.to_csv(spike_path, index=False)
        metadata_doc["spike_table_path"] = os.path.basename(spike_path)
        metadata_doc["spike_count"] = int(len(spike_table))
        if "worst_wavelength_nm" in spike_table.columns:
            metadata_doc["affected_wavelength_count"] = int(spike_table["worst_wavelength_nm"].nunique())
        metadata_doc["modified_spike_count"] = (
            int((spike_table["spike_status"] != "detected").sum())
            if "spike_status" in spike_table.columns
            else 0
        )

    with open(metadata_path, "w") as f:
        json.dump(metadata_doc, f, indent=2)

    return {
        "despike_root": despike_root,
        "correction_path": correction_path if correction_df is not None else None,
        "spike_path": spike_path if spike_table is not None else None,
        "metadata_path": metadata_path,
        "metadata": metadata_doc,
    }


def load_project_despike_state(project_root: str, project_name: str):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")

    _, correction_path, spike_path, metadata_path = _despike_paths(project_root, str(project_name).strip())
    if not os.path.exists(correction_path) and not os.path.exists(spike_path) and not os.path.exists(metadata_path):
        return None

    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
    else:
        metadata = {
            "schema_version": 0,
            "project_name": str(project_name).strip(),
            "migration_note": "Loaded legacy despike state without metadata.",
        }

    correction_df = _read_optional_csv(correction_path)
    spike_df = _read_optional_csv(spike_path)

    return {
        "metadata": metadata,
        "correction_df": correction_df,
        "spike_df": spike_df,
        "spike_state_df": spike_df,
        "correction_path": correction_path,
        "spike_path": spike_path,
        "metadata_path": metadata_path,
    }


def load_project_despike_manifest(project_root: str, project_name: str):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")

    _, correction_path, spike_path, metadata_path = _despike_paths(project_root, str(project_name).strip())
    if not os.path.exists(correction_path) and not os.path.exists(spike_path) and not os.path.exists(metadata_path):
        return None

    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
    else:
        metadata = {
            "schema_version": 0,
            "project_name": str(project_name).strip(),
            "migration_note": "Loaded legacy despike state without metadata.",
        }

    return {
        "metadata": metadata,
        "correction_path": correction_path,
        "spike_path": spike_path,
        "metadata_path": metadata_path,
        "has_correction_table": os.path.exists(correction_path),
        "has_spike_table": os.path.exists(spike_path),
    }


def load_project_spike_table(project_root: str, project_name: str):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    _, _correction_path, spike_path, _metadata_path = _despike_paths(project_root, str(project_name).strip())
    return _read_optional_csv(spike_path)


def load_project_correction_table(project_root: str, project_name: str):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    _, correction_path, _spike_path, _metadata_path = _despike_paths(project_root, str(project_name).strip())
    return _read_optional_csv(correction_path)


__all__ = [
    "load_project_despike_manifest",
    "load_project_despike_state",
    "load_project_correction_table",
    "load_project_spike_table",
    "save_project_despike_state",
]
