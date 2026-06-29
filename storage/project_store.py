"""Project bootstrap helpers."""

from __future__ import annotations

import json
import os

import numpy as np

from .project_paths import (
    get_new_york_timestamp,
    get_project_dir,
    get_project_manifest_path,
    json_ready,
    list_mask_names,
)


MISSING_RAW_PATH_MESSAGE = "Original raw dataset path not found. Please relink or restore the raw folder."


def _raw_data_metadata(raw_file_path, cube_array, waves_array):
    if raw_file_path is None or str(raw_file_path).strip() == "":
        raise ValueError("Raw dataset path is required for project storage.")

    original_path = os.path.abspath(os.path.expanduser(str(raw_file_path).strip()))
    if not os.path.exists(original_path):
        raise FileNotFoundError(MISSING_RAW_PATH_MESSAGE)
    expected_files = [original_path]
    hdr_path = original_path.replace("raw", "raw.hdr")
    if hdr_path != original_path:
        expected_files.append(hdr_path)

    return {
        "original_path": original_path,
        "dataset_name": os.path.basename(os.path.normpath(original_path)),
        "loader_type": "load_new_raw_dataset",
        "expected_files": expected_files,
        "shape": list(cube_array.shape),
        "wavelength_count": int(len(waves_array)),
        "wavelengths_source": "raw_header",
    }


def load_project_manifest(project_root, project_name):
    manifest_path = get_project_manifest_path(project_root, project_name)
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Project manifest not found: {manifest_path}")
    with open(manifest_path, "r") as f:
        return json.load(f)


def save_project_manifest(project_root, project_name, manifest):
    manifest_path = get_project_manifest_path(project_root, project_name)
    with open(manifest_path, "w") as f:
        json.dump(json_ready(manifest), f, indent=2)
    return manifest_path


def update_project_mask_names(project_root, project_name, mask_names):
    manifest = load_project_manifest(project_root, project_name)
    manifest["mask_names"] = list(mask_names or [])
    manifest["updated_at"] = get_new_york_timestamp()
    save_project_manifest(project_root, project_name, manifest)
    return manifest


def get_project_raw_data(project_root, project_name):
    manifest = load_project_manifest(project_root, project_name)
    raw_data = dict(manifest.get("raw_data") or {})
    original_path = raw_data.get("original_path")
    if original_path is None or str(original_path).strip() == "":
        raise FileNotFoundError(MISSING_RAW_PATH_MESSAGE)
    raw_data["original_path"] = os.path.abspath(os.path.expanduser(str(original_path)))
    return raw_data


def validate_project_raw_path(project_root, project_name):
    raw_data = get_project_raw_data(project_root, project_name)
    original_path = raw_data["original_path"]
    if not os.path.exists(original_path):
        raise FileNotFoundError(MISSING_RAW_PATH_MESSAGE)
    return original_path


def save_project(
    project_root,
    project_name,
    cube_data,
    waves,
    raw_file_path=None,
    workflow_metadata=None,
):
    """Create the minimum persistent project container without requiring a mask."""

    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    if cube_data is None or waves is None:
        raise ValueError("cube_data and waves must not be None.")

    project_name = str(project_name).strip()
    project_dir = get_project_dir(project_root, project_name)
    manifest_path = get_project_manifest_path(project_root, project_name)
    is_new_project = not os.path.exists(project_dir)

    masks_dir = os.path.join(project_dir, "masks")
    clusters_dir = os.path.join(project_dir, "clusters")
    analyses_dir = os.path.join(project_dir, "analyses")

    os.makedirs(project_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(clusters_dir, exist_ok=True)
    os.makedirs(analyses_dir, exist_ok=True)

    cube_array = np.asarray(cube_data)
    waves_array = np.asarray(waves)
    raw_data = _raw_data_metadata(raw_file_path, cube_array, waves_array)

    workflow_metadata = json_ready(workflow_metadata or {})
    manifest = {
        "schema_version": 3,
        "project_name": project_name,
        "created_at": get_new_york_timestamp(),
        "updated_at": get_new_york_timestamp(),
        "raw_data": raw_data,
        "artifact_roots": {
            "masks": "masks",
            "clusters": "clusters",
            "analyses": "analyses",
            "despike": "despike",
        },
        "mask_names": list_mask_names(masks_dir),
        "workflow": workflow_metadata,
    }
    save_project_manifest(project_root, project_name, manifest)

    return {
        "project_dir": project_dir,
        "project_manifest_path": manifest_path,
        "is_new_project": is_new_project,
    }
