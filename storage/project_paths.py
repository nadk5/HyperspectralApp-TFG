"""Project storage paths, timestamps, and JSON-safe conversion helpers."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - useful for lightweight smoke checks.
    np = None


def sanitize_name(value: Any, default: str = "item") -> str:
    text = str(value).strip()
    if text == "":
        return default
    allowed = []
    for char in text:
        if char.isalnum() or char in ("-", "_"):
            allowed.append(char)
        elif char in (" ", "/", "\\", "|", ":"):
            allowed.append("_")
    sanitized = "".join(allowed).strip("_")
    return sanitized or default


def json_ready(value: Any) -> Any:
    """Convert common scientific Python values into JSON-serializable values."""

    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
    return value


def get_new_york_timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d_%H-%M-%S")


def get_project_dir(project_root: str, project_name: str) -> str:
    return os.path.join(project_root, project_name)


def get_project_manifest_path(project_root: str, project_name: str) -> str:
    return os.path.join(get_project_dir(project_root, project_name), "project.json")


def get_masks_root(project_root: str, project_name: str) -> str:
    return os.path.join(get_project_dir(project_root, project_name), "masks")


def get_mask_dir(project_root: str, project_name: str, mask_name: str) -> str:
    return os.path.join(get_masks_root(project_root, project_name), str(mask_name))


def get_mask_array_path(project_root: str, project_name: str, mask_name: str) -> str:
    return os.path.join(get_mask_dir(project_root, project_name, mask_name), "mask.npy")


def get_mask_metadata_path(project_root: str, project_name: str, mask_name: str) -> str:
    return os.path.join(get_mask_dir(project_root, project_name, mask_name), "metadata.json")


def get_analysis_runs_root(project_root: str, project_name: str) -> str:
    return os.path.join(get_project_dir(project_root, project_name), "analyses")


def get_flat_analysis_run_dir(project_root: str, project_name: str, run_id: str) -> str:
    return os.path.join(get_analysis_runs_root(project_root, project_name), sanitize_name(run_id, default="analysis_run"))


def get_clusters_root(project_root: str, project_name: str) -> str:
    return os.path.join(get_project_dir(project_root, project_name), "clusters")


def get_despike_root(project_root: str, project_name: str) -> str:
    return os.path.join(get_project_dir(project_root, project_name), "despike")


def normalize_cluster_scope(source_scope: str | None, source_name: str | None = None) -> tuple[str, str | None]:
    scope = str(source_scope or "mask").strip().lower()
    if scope in {"whole_image", "whole-image", "wholeimage", "full_image", "full-image"}:
        return "whole_image", None
    if scope != "mask":
        raise ValueError(f"Unsupported cluster source scope: {source_scope}")
    name = str(source_name or "").strip()
    if name == "":
        raise ValueError("Mask-scoped cluster artifacts require a source name.")
    return "mask", name


def get_cluster_scope_root(project_root: str, project_name: str, source_scope: str, source_name: str | None = None) -> str:
    scope, name = normalize_cluster_scope(source_scope, source_name)
    clusters_root = get_clusters_root(project_root, project_name)
    if scope == "whole_image":
        return os.path.join(clusters_root, "whole_image")
    return os.path.join(clusters_root, "masks", sanitize_name(name, default="mask"))


def get_canonical_cluster_artifacts_root(project_root: str, project_name: str) -> str:
    return get_clusters_root(project_root, project_name)


def get_mask_cluster_artifacts_root(project_root: str, project_name: str, mask_name: str) -> str:
    return get_cluster_scope_root(project_root, project_name, "mask", mask_name)


def get_cluster_artifact_dir(project_root: str, project_name: str, source_scope: str, source_name: str | None, artifact_id: str) -> str:
    return os.path.join(
        get_canonical_cluster_artifacts_root(project_root, project_name),
        sanitize_name(artifact_id, default="cluster_artifact"),
    )


def list_mask_names(masks_dir: str):
    if not os.path.exists(masks_dir):
        return []
    return sorted(
        name
        for name in os.listdir(masks_dir)
        if os.path.isdir(os.path.join(masks_dir, name))
        and os.path.exists(os.path.join(masks_dir, name, "mask.npy"))
    )


def list_subdirectories(directory: str):
    if not os.path.exists(directory):
        return []
    return sorted(name for name in os.listdir(directory) if os.path.isdir(os.path.join(directory, name)))
