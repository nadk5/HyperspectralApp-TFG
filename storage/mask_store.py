"""Mask persistence helpers."""

from __future__ import annotations

import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from hyperspectral_io import load_new_raw_dataset

from .project_paths import (
    get_mask_array_path,
    get_mask_dir,
    get_mask_metadata_path,
    get_masks_root,
    get_project_dir,
    json_ready,
    list_mask_names,
    get_new_york_timestamp,
)
from .project_store import (
    get_project_raw_data,
    load_project_manifest,
    save_project as save_project_container,
    update_project_mask_names,
    validate_project_raw_path,
)


DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX = 5


def _next_available_mask_name(masks_dir, requested_name):
    requested_name = str(requested_name).strip()
    if requested_name == "":
        raise ValueError("Mask name is empty.")
    candidate = requested_name
    suffix = 1
    while os.path.exists(os.path.join(masks_dir, candidate)):
        candidate = f"{requested_name} ({suffix})"
        suffix += 1
    return candidate


def _next_available_import_mask_name(masks_dir, requested_name):
    requested_name = str(requested_name).strip()
    if requested_name == "":
        raise ValueError("Mask name is empty.")
    if not os.path.exists(os.path.join(masks_dir, requested_name)):
        return requested_name
    suffix = 1
    while True:
        candidate = f"{requested_name}_imported_{suffix}"
        if not os.path.exists(os.path.join(masks_dir, candidate)):
            return candidate
        suffix += 1


def _read_json_if_present(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def _file_mtime_timestamp(path):
    if not path or not os.path.exists(path):
        return None
    try:
        return datetime.fromtimestamp(os.path.getmtime(path), ZoneInfo("America/New_York")).strftime("%Y-%m-%d_%H-%M-%S")
    except OSError:
        return None


def _metadata_timestamp(metadata, fallback_path=None):
    metadata = dict(metadata or {})
    return (
        metadata.get("updated_at")
        or metadata.get("imported_at")
        or metadata.get("created_at")
        or _file_mtime_timestamp(fallback_path)
    )


def _image_shape_from_raw_data(raw_data):
    shape = (raw_data or {}).get("shape")
    if shape and len(shape) >= 3:
        return list(shape[1:3])
    return None


def _project_manifest_summary(project_root, project_name):
    manifest = load_project_manifest(project_root, project_name)
    raw_data = dict(manifest.get("raw_data") or {})
    raw_path = raw_data.get("original_path")
    absolute_raw_path = None
    if raw_path is not None and str(raw_path).strip() != "":
        absolute_raw_path = os.path.abspath(os.path.expanduser(str(raw_path).strip()))
    dataset_name = raw_data.get("dataset_name") or os.path.basename(os.path.normpath(str(raw_path or ""))) or "n/a"
    return {
        "project_name": project_name,
        "manifest": manifest,
        "raw_data": raw_data,
        "raw_file_path": absolute_raw_path,
        "normalized_raw_file_path": normalize_raw_path_for_match(absolute_raw_path),
        "dataset_name": dataset_name,
        "image_shape": _image_shape_from_raw_data(raw_data),
    }


def classify_mask_shape_compatibility(source_shape, target_shape, *, horizontal_tolerance=DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX):
    if source_shape is None or target_shape is None:
        return "incompatible_shape"
    if len(source_shape) != 2 or len(target_shape) != 2:
        return "incompatible_shape"
    source_rows, source_cols = (int(source_shape[0]), int(source_shape[1]))
    target_rows, target_cols = (int(target_shape[0]), int(target_shape[1]))
    if source_rows == target_rows and source_cols == target_cols:
        return "exact_match"
    if source_rows == target_rows and abs(source_cols - target_cols) <= int(horizontal_tolerance):
        return "horizontal_small_mismatch"
    return "incompatible_shape"


def horizontal_crop_pad_mask(mask, target_shape, x_offset=0):
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Invalid mask format: expected a 2D mask, got shape {tuple(arr.shape)}.")
    if target_shape is None or len(target_shape) != 2:
        raise ValueError("Target image shape must be a 2D shape.")
    target_rows, target_cols = (int(target_shape[0]), int(target_shape[1]))
    source_rows, source_cols = arr.shape
    if source_rows != target_rows:
        raise ValueError(f"Source mask height {source_rows} does not match target image height {target_rows}.")
    result = np.zeros((target_rows, target_cols), dtype=arr.dtype)
    offset = int(x_offset)
    source_start = max(0, -offset)
    target_start = max(0, offset)
    copy_width = min(source_cols - source_start, target_cols - target_start)
    if copy_width > 0:
        result[:, target_start:target_start + copy_width] = arr[:, source_start:source_start + copy_width]
    return result


def normalize_raw_path_for_match(path):
    if path is None or str(path).strip() == "":
        return ""
    expanded = os.path.expanduser(str(path).strip())
    absolute = os.path.abspath(expanded)
    return os.path.normcase(os.path.realpath(absolute))


def _raw_paths_match(left_path, right_path):
    if left_path is None or right_path is None:
        return False
    left = os.path.abspath(os.path.expanduser(str(left_path).strip()))
    right = os.path.abspath(os.path.expanduser(str(right_path).strip()))
    if left == "" or right == "":
        return False
    try:
        if os.path.exists(left) and os.path.exists(right) and os.path.samefile(left, right):
            return True
    except OSError:
        pass
    return normalize_raw_path_for_match(left) == normalize_raw_path_for_match(right)


def _project_raw_path_from_manifest(project_root, project_name):
    manifest = load_project_manifest(project_root, project_name)
    raw_data = dict(manifest.get("raw_data") or {})
    raw_path = raw_data.get("original_path")
    if raw_path is None or str(raw_path).strip() == "":
        raise FileNotFoundError("Project raw image path is missing.")
    return os.path.abspath(os.path.expanduser(str(raw_path).strip())), manifest


def _project_descriptor(project_root, project_name, manifest, raw_path):
    masks = list_masks(project_root, project_name)
    return {
        "project_name": project_name,
        "project_dir": get_project_dir(project_root, project_name),
        "raw_file_path": raw_path,
        "normalized_raw_file_path": normalize_raw_path_for_match(raw_path),
        "raw_data": dict(manifest.get("raw_data") or {}),
        "mask_count": len(masks),
        "mask_names": masks,
    }


def find_projects_with_same_raw_path(project_root, current_project):
    if current_project is None or str(current_project).strip() == "":
        return []
    current_project = str(current_project).strip()
    current_raw_path, _current_manifest = _project_raw_path_from_manifest(project_root, current_project)
    matches = []
    for project_name in list_projects(project_root):
        if project_name == current_project:
            continue
        try:
            candidate_raw_path, candidate_manifest = _project_raw_path_from_manifest(project_root, project_name)
        except Exception:
            continue
        if _raw_paths_match(current_raw_path, candidate_raw_path):
            matches.append(_project_descriptor(project_root, project_name, candidate_manifest, candidate_raw_path))
    return matches


def list_masks_for_project(project_root, project_name):
    if project_name is None or str(project_name).strip() == "":
        return []
    project_name = str(project_name).strip()
    masks_dir = get_masks_root(project_root, project_name)
    descriptors = []
    for mask_name in list_mask_names(masks_dir):
        mask_path = get_mask_array_path(project_root, project_name, mask_name)
        metadata_path = get_mask_metadata_path(project_root, project_name, mask_name)
        metadata = _read_json_if_present(metadata_path) or {}
        shape = metadata.get("shape")
        pixel_count = metadata.get("pixel_count")
        try:
            mask_arr = np.load(mask_path, mmap_mode="r")
            shape = list(mask_arr.shape)
        except Exception:
            pass
        descriptors.append({
            "project_name": project_name,
            "mask_name": mask_name,
            "mask_path": mask_path,
            "metadata_path": metadata_path if os.path.exists(metadata_path) else None,
            "shape": shape,
            "pixel_count": pixel_count,
            "modified_at": _metadata_timestamp(metadata, mask_path),
            "metadata": metadata,
        })
    return descriptors


def discover_importable_masks(
    project_root,
    current_project,
    current_image_shape=None,
    current_raw_path=None,
    horizontal_tolerance=DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX,
):
    """Return lightweight mask summaries from every other project.

    The scan reads project manifests and mask metadata first. It only opens mask
    arrays with memory mapping when metadata does not already provide enough
    shape information, and it never loads full mask contents.
    """

    if current_project is None or str(current_project).strip() == "":
        return {"same_image": [], "other_projects": [], "all": []}
    current_project = str(current_project).strip()
    current_summary = _project_manifest_summary(project_root, current_project)
    manifest_raw_path = current_summary.get("raw_file_path")
    if current_raw_path is not None and not _raw_paths_match(manifest_raw_path, current_raw_path):
        raise ValueError("Loaded raw image path does not match the current project raw image path.")
    current_shape = list(current_image_shape) if current_image_shape is not None else current_summary.get("image_shape")

    summaries = []
    for project_name in list_projects(project_root):
        if project_name == current_project:
            continue
        try:
            source_summary = _project_manifest_summary(project_root, project_name)
            masks = list_masks_for_project(project_root, project_name)
        except Exception:
            continue
        raw_paths_match = _raw_paths_match(manifest_raw_path, source_summary.get("raw_file_path"))
        for mask in masks:
            mask_shape = mask.get("shape")
            mask_shape_tuple = tuple(mask_shape) if mask_shape is not None else None
            current_shape_tuple = tuple(current_shape) if current_shape is not None else None
            shape_compatibility = classify_mask_shape_compatibility(
                mask_shape_tuple,
                current_shape_tuple,
                horizontal_tolerance=horizontal_tolerance,
            )
            shape_matches = shape_compatibility == "exact_match"
            horizontal_small_mismatch = shape_compatibility == "horizontal_small_mismatch"
            warnings = []
            if raw_paths_match and shape_matches:
                group = "same_image"
                status = "same_image"
            elif raw_paths_match:
                group = "same_image"
                if horizontal_small_mismatch:
                    status = "same_image_horizontal_small_mismatch"
                    warnings.append("Small width mismatch - horizontal alignment required before import.")
                else:
                    status = "same_image_shape_mismatch"
                    warnings.append("Mask dimensions do not match the current image. Import is blocked.")
            elif shape_matches:
                group = "other_projects"
                status = "external_same_shape"
                warnings.append(
                    "Source project uses a different dataset. Spatial alignment is not guaranteed; "
                    "the mask will be imported as a pixel mask only."
                )
            elif horizontal_small_mismatch:
                group = "other_projects"
                status = "external_horizontal_small_mismatch"
                warnings.append("Small width mismatch - horizontal alignment required before import.")
                warnings.append(
                    "Source project uses a different dataset. Spatial alignment is not guaranteed; "
                    "the aligned mask will be imported as a pixel mask after manual horizontal crop/pad."
                )
            else:
                group = "other_projects"
                status = "external_shape_mismatch"
                warnings.append("Mask dimensions do not match the current image. Import is blocked.")
                warnings.append(
                    "Source project uses a different dataset. Spatial alignment is not guaranteed."
                )
            summaries.append({
                "group": group,
                "compatibility_status": status,
                "import_allowed": bool(shape_matches),
                "alignment_allowed": bool(horizontal_small_mismatch),
                "shape_compatibility": shape_compatibility,
                "horizontal_tolerance": int(horizontal_tolerance),
                "requires_external_confirmation": bool(status == "external_same_shape"),
                "warnings": warnings,
                "project_name": project_name,
                "source_project_name": project_name,
                "source_image_name": source_summary.get("dataset_name"),
                "source_raw_file_path": source_summary.get("raw_file_path"),
                "source_normalized_raw_file_path": source_summary.get("normalized_raw_file_path"),
                "source_image_shape": source_summary.get("image_shape"),
                "mask_name": mask.get("mask_name"),
                "mask_path": mask.get("mask_path"),
                "metadata_path": mask.get("metadata_path"),
                "shape": mask.get("shape"),
                "pixel_count": mask.get("pixel_count"),
                "modified_at": mask.get("modified_at"),
                "metadata": dict(mask.get("metadata") or {}),
                "current_project": current_project,
                "current_image_shape": current_shape,
                "current_raw_file_path": manifest_raw_path,
                "current_normalized_raw_file_path": current_summary.get("normalized_raw_file_path"),
                "current_image_name": current_summary.get("dataset_name"),
                "raw_path_match_confirmed": bool(raw_paths_match),
                "imported_from_external_project": bool(not raw_paths_match),
            })
    return {
        "same_image": [item for item in summaries if item["group"] == "same_image"],
        "other_projects": [item for item in summaries if item["group"] == "other_projects"],
        "all": summaries,
    }


def load_mask_array_from_project(project_root, project_name, mask_name):
    """Load one saved mask array without changing any project metadata."""

    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Source project is required.")
    if mask_name is None or str(mask_name).strip() == "":
        raise ValueError("Source mask is required.")
    project_name = str(project_name).strip()
    mask_name = str(mask_name).strip()
    project_dir = get_project_dir(project_root, project_name)
    if not os.path.isdir(project_dir):
        raise FileNotFoundError(f"Source project folder not found: {project_dir}")
    mask_path = get_mask_array_path(project_root, project_name, mask_name)
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Source mask file not found: {mask_path}")
    try:
        mask = np.load(mask_path)
    except Exception as exc:
        raise ValueError(f"Invalid mask file format: {exc}") from exc
    if mask.ndim != 2:
        raise ValueError(f"Invalid mask format: expected a 2D mask, got shape {tuple(mask.shape)}.")
    if mask.dtype == object:
        raise ValueError("Invalid mask format: object arrays are not supported.")
    try:
        return np.asarray(mask).astype(bool)
    except Exception as exc:
        raise ValueError(f"Invalid mask format: could not convert mask to boolean values: {exc}") from exc


def load_raw_mask_array_from_project(project_root, project_name, mask_name):
    """Load one saved mask array while preserving integer/binary labels."""

    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Source project is required.")
    if mask_name is None or str(mask_name).strip() == "":
        raise ValueError("Source mask is required.")
    project_name = str(project_name).strip()
    mask_name = str(mask_name).strip()
    mask_path = get_mask_array_path(project_root, project_name, mask_name)
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Source mask file not found: {mask_path}")
    try:
        mask = np.load(mask_path)
    except Exception as exc:
        raise ValueError(f"Invalid mask file format: {exc}") from exc
    if mask.ndim != 2:
        raise ValueError(f"Invalid mask format: expected a 2D mask, got shape {tuple(mask.shape)}.")
    if mask.dtype == object:
        raise ValueError("Invalid mask format: object arrays are not supported.")
    return np.asarray(mask)


def validate_mask_compatibility(
    *,
    project_root,
    current_project,
    source_project,
    source_mask_name,
    current_image_shape=None,
    current_raw_path=None,
    allow_external_project=False,
):
    if current_project is None or str(current_project).strip() == "":
        raise ValueError("Current project is required.")
    if source_project is None or str(source_project).strip() == "":
        raise ValueError("Source project is required.")
    if source_mask_name is None or str(source_mask_name).strip() == "":
        raise ValueError("Source mask is required.")

    current_project = str(current_project).strip()
    source_project = str(source_project).strip()
    source_mask_name = str(source_mask_name).strip()

    manifest_raw_path, current_manifest = _project_raw_path_from_manifest(project_root, current_project)
    if current_raw_path is not None and not _raw_paths_match(manifest_raw_path, current_raw_path):
        raise ValueError("Loaded raw image path does not match the current project raw image path.")
    current_raw_path = manifest_raw_path
    source_summary = _project_manifest_summary(project_root, source_project)
    source_manifest = source_summary["manifest"]
    source_raw_path = source_summary.get("raw_file_path")
    raw_paths_match = _raw_paths_match(current_raw_path, source_raw_path)
    if not raw_paths_match and not allow_external_project:
        raise ValueError("Source project raw image path does not match the current project raw image path.")

    mask_path = get_mask_array_path(project_root, source_project, source_mask_name)
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Source mask file not found: {mask_path}")
    source_mask = np.load(mask_path, mmap_mode="r")
    source_shape = tuple(source_mask.shape)
    if current_image_shape is None:
        raw_shape = (current_manifest.get("raw_data") or {}).get("shape")
        if raw_shape and len(raw_shape) >= 3:
            current_image_shape = tuple(raw_shape[1:3])
    if current_image_shape is not None and tuple(source_shape) != tuple(current_image_shape):
        raise ValueError(f"Source mask shape {source_shape} does not match current image shape {tuple(current_image_shape)}.")
    imported_from_external_project = bool(not raw_paths_match)
    compatibility_status = "external_same_shape" if imported_from_external_project else "same_image"
    warnings = []
    if imported_from_external_project:
        warnings.append(
            "Source project uses a different dataset. Spatial alignment is not guaranteed; "
            "the mask was imported as a pixel mask only."
        )

    return {
        "current_project": current_project,
        "source_project": source_project,
        "source_mask_name": source_mask_name,
        "source_mask_path": mask_path,
        "source_mask_shape": list(source_shape),
        "current_raw_file_path": current_raw_path,
        "source_raw_file_path": source_raw_path,
        "current_normalized_raw_file_path": normalize_raw_path_for_match(current_raw_path),
        "source_normalized_raw_file_path": normalize_raw_path_for_match(source_raw_path),
        "raw_path_match_confirmed": bool(raw_paths_match),
        "imported_from_external_project": imported_from_external_project,
        "compatibility_status": compatibility_status,
        "compatibility_warnings": warnings,
        "source_image_name": source_summary.get("dataset_name"),
        "source_image_shape": source_summary.get("image_shape"),
        "current_image_name": (current_manifest.get("raw_data") or {}).get("dataset_name"),
        "current_image_shape": list(current_image_shape) if current_image_shape is not None else None,
        "current_project_manifest": current_manifest,
        "source_project_manifest": source_manifest,
    }


def import_mask_to_current_project(
    *,
    project_root,
    current_project,
    source_project,
    source_mask_name,
    new_mask_name,
    current_image_shape=None,
    current_raw_path=None,
    allow_external_project=False,
    external_import_confirmed=False,
    import_warning=None,
):
    if new_mask_name is None or str(new_mask_name).strip() == "":
        raise ValueError("New mask name is required.")

    compatibility = validate_mask_compatibility(
        project_root=project_root,
        current_project=current_project,
        source_project=source_project,
        source_mask_name=source_mask_name,
        current_image_shape=current_image_shape,
        current_raw_path=current_raw_path,
        allow_external_project=allow_external_project,
    )
    if compatibility.get("imported_from_external_project") and not external_import_confirmed:
        raise ValueError("External project mask import requires explicit confirmation.")
    source_mask = np.load(compatibility["source_mask_path"]).astype(bool)
    masks_dir = get_masks_root(project_root, current_project)
    os.makedirs(masks_dir, exist_ok=True)
    final_mask_name = _next_available_import_mask_name(masks_dir, str(new_mask_name).strip())
    final_mask_dir = get_mask_dir(project_root, current_project, final_mask_name)
    os.makedirs(final_mask_dir, exist_ok=True)
    final_mask_path = get_mask_array_path(project_root, current_project, final_mask_name)
    np.save(final_mask_path, source_mask)

    source_metadata_path = get_mask_metadata_path(project_root, source_project, source_mask_name)
    source_metadata = _read_json_if_present(source_metadata_path)
    metadata_path = get_mask_metadata_path(project_root, current_project, final_mask_name)
    imported_at = get_new_york_timestamp()
    metadata_doc = {
        "source_type": "imported_mask",
        "creation_method": "imported_mask",
        "requested_mask_name": str(new_mask_name).strip(),
        "mask_name": final_mask_name,
        "created_at": imported_at,
        "imported_at": imported_at,
        "import_timestamp": imported_at,
        "pixel_count": int(source_mask.sum()),
        "shape": list(source_mask.shape),
        "original_mask_shape": compatibility["source_mask_shape"],
        "source_project": source_project,
        "source_project_name": source_project,
        "source_project_id": None,
        "source_mask_name": source_mask_name,
        "source_mask_path": compatibility["source_mask_path"],
        "source_mask_metadata_path": source_metadata_path if os.path.exists(source_metadata_path) else None,
        "source_mask_metadata": source_metadata,
        "source_image_id": None,
        "source_image_name": compatibility.get("source_image_name"),
        "source_image_shape": compatibility.get("source_image_shape"),
        "current_project": current_project,
        "current_image_name": compatibility.get("current_image_name"),
        "current_image_shape": compatibility.get("current_image_shape"),
        "current_raw_file_path": compatibility["current_raw_file_path"],
        "source_raw_file_path": compatibility["source_raw_file_path"],
        "current_normalized_raw_file_path": compatibility["current_normalized_raw_file_path"],
        "source_normalized_raw_file_path": compatibility["source_normalized_raw_file_path"],
        "raw_path_match_confirmed": compatibility["raw_path_match_confirmed"],
        "imported_from_external_project": compatibility["imported_from_external_project"],
        "compatibility_status": compatibility["compatibility_status"],
        "compatibility_warnings": compatibility["compatibility_warnings"],
        "warning_shown_at_import": import_warning,
    }
    with open(metadata_path, "w") as f:
        json.dump(json_ready(metadata_doc), f, indent=2)

    project_dir = get_project_dir(project_root, current_project)
    mask_names = list_mask_names(masks_dir)
    update_project_mask_names(project_root, current_project, mask_names)

    return {
        "project_dir": project_dir,
        "mask_name": final_mask_name,
        "requested_mask_name": str(new_mask_name).strip(),
        "mask_path": final_mask_path,
        "mask_metadata_path": metadata_path,
        "source_project": source_project,
        "source_mask_name": source_mask_name,
        "source_mask_path": compatibility["source_mask_path"],
        "mask_names": mask_names,
        "provenance": metadata_doc,
    }


def validate_mask_compatibility_for_alignment(
    *,
    project_root,
    current_project,
    source_project,
    source_mask_name,
    current_image_shape,
    current_raw_path=None,
    horizontal_tolerance=DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX,
):
    if current_project is None or str(current_project).strip() == "":
        raise ValueError("Current project is required.")
    if source_project is None or str(source_project).strip() == "":
        raise ValueError("Source project is required.")
    if source_mask_name is None or str(source_mask_name).strip() == "":
        raise ValueError("Source mask is required.")
    current_project = str(current_project).strip()
    source_project = str(source_project).strip()
    source_mask_name = str(source_mask_name).strip()

    manifest_raw_path, current_manifest = _project_raw_path_from_manifest(project_root, current_project)
    if current_raw_path is not None and not _raw_paths_match(manifest_raw_path, current_raw_path):
        raise ValueError("Loaded raw image path does not match the current project raw image path.")
    current_raw_path = manifest_raw_path
    source_summary = _project_manifest_summary(project_root, source_project)
    source_manifest = source_summary["manifest"]
    source_raw_path = source_summary.get("raw_file_path")
    raw_paths_match = _raw_paths_match(current_raw_path, source_raw_path)

    mask_path = get_mask_array_path(project_root, source_project, source_mask_name)
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Source mask file not found: {mask_path}")
    source_mask = np.load(mask_path, mmap_mode="r")
    source_shape = tuple(source_mask.shape)
    target_shape = tuple(current_image_shape)
    shape_compatibility = classify_mask_shape_compatibility(
        source_shape,
        target_shape,
        horizontal_tolerance=horizontal_tolerance,
    )
    if shape_compatibility != "horizontal_small_mismatch":
        raise ValueError(
            f"Source mask shape {source_shape} is not a small horizontal mismatch with current image shape {target_shape}."
        )
    compatibility_status = (
        "external_horizontal_small_mismatch"
        if not raw_paths_match
        else "same_image_horizontal_small_mismatch"
    )
    warnings = [
        "Small width mismatch - horizontal alignment was required before import.",
    ]
    if not raw_paths_match:
        warnings.append(
            "Source project uses a different dataset. Spatial alignment is not guaranteed; "
            "the mask was manually aligned with horizontal crop/pad."
        )

    return {
        "current_project": current_project,
        "source_project": source_project,
        "source_mask_name": source_mask_name,
        "source_mask_path": mask_path,
        "source_mask_shape": list(source_shape),
        "current_raw_file_path": current_raw_path,
        "source_raw_file_path": source_raw_path,
        "current_normalized_raw_file_path": normalize_raw_path_for_match(current_raw_path),
        "source_normalized_raw_file_path": normalize_raw_path_for_match(source_raw_path),
        "raw_path_match_confirmed": bool(raw_paths_match),
        "imported_from_external_project": bool(not raw_paths_match),
        "compatibility_status": compatibility_status,
        "compatibility_warnings": warnings,
        "source_image_name": source_summary.get("dataset_name"),
        "source_image_shape": source_summary.get("image_shape"),
        "current_image_name": (current_manifest.get("raw_data") or {}).get("dataset_name"),
        "current_image_shape": list(target_shape),
        "current_project_manifest": current_manifest,
        "source_project_manifest": source_manifest,
    }


def import_aligned_mask_to_current_project(
    *,
    project_root,
    current_project,
    source_project,
    source_mask_name,
    new_mask_name,
    current_image_shape,
    x_offset,
    current_raw_path=None,
    horizontal_tolerance=DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX,
    warning_acknowledged=False,
    import_warning=None,
):
    if new_mask_name is None or str(new_mask_name).strip() == "":
        raise ValueError("New mask name is required.")
    if not warning_acknowledged:
        raise ValueError("Aligned external mask import requires warning acknowledgement.")

    compatibility = validate_mask_compatibility_for_alignment(
        project_root=project_root,
        current_project=current_project,
        source_project=source_project,
        source_mask_name=source_mask_name,
        current_image_shape=current_image_shape,
        current_raw_path=current_raw_path,
        horizontal_tolerance=horizontal_tolerance,
    )
    source_mask = load_raw_mask_array_from_project(project_root, source_project, source_mask_name)
    aligned_mask = horizontal_crop_pad_mask(source_mask, current_image_shape, x_offset=x_offset)
    masks_dir = get_masks_root(project_root, current_project)
    os.makedirs(masks_dir, exist_ok=True)
    final_mask_name = _next_available_import_mask_name(masks_dir, str(new_mask_name).strip())
    final_mask_dir = get_mask_dir(project_root, current_project, final_mask_name)
    os.makedirs(final_mask_dir, exist_ok=True)
    final_mask_path = get_mask_array_path(project_root, current_project, final_mask_name)
    np.save(final_mask_path, aligned_mask)

    source_metadata_path = get_mask_metadata_path(project_root, source_project, source_mask_name)
    source_metadata = _read_json_if_present(source_metadata_path)
    metadata_path = get_mask_metadata_path(project_root, current_project, final_mask_name)
    imported_at = get_new_york_timestamp()
    metadata_doc = {
        "source_type": "imported_mask",
        "creation_method": "imported_mask",
        "requested_mask_name": str(new_mask_name).strip(),
        "mask_name": final_mask_name,
        "created_at": imported_at,
        "imported_at": imported_at,
        "import_timestamp": imported_at,
        "pixel_count": int(np.count_nonzero(aligned_mask)),
        "shape": list(aligned_mask.shape),
        "original_mask_shape": compatibility["source_mask_shape"],
        "source_project": source_project,
        "source_project_name": source_project,
        "source_project_id": None,
        "source_mask_name": source_mask_name,
        "source_mask_shape": compatibility["source_mask_shape"],
        "source_mask_path": compatibility["source_mask_path"],
        "source_mask_metadata_path": source_metadata_path if os.path.exists(source_metadata_path) else None,
        "source_mask_metadata": source_metadata,
        "source_image_id": None,
        "source_dataset_name": compatibility.get("source_image_name"),
        "source_image_name": compatibility.get("source_image_name"),
        "source_image_shape": compatibility.get("source_image_shape"),
        "target_image_shape": list(current_image_shape),
        "current_project": current_project,
        "current_image_name": compatibility.get("current_image_name"),
        "current_image_shape": list(current_image_shape),
        "current_raw_file_path": compatibility["current_raw_file_path"],
        "source_raw_file_path": compatibility["source_raw_file_path"],
        "current_normalized_raw_file_path": compatibility["current_normalized_raw_file_path"],
        "source_normalized_raw_file_path": compatibility["source_normalized_raw_file_path"],
        "raw_path_match_confirmed": compatibility["raw_path_match_confirmed"],
        "imported_from_external_project": compatibility["imported_from_external_project"],
        "compatibility_status": "aligned_horizontal_crop_pad",
        "original_compatibility_status": compatibility["compatibility_status"],
        "compatibility_warnings": compatibility["compatibility_warnings"],
        "warning_shown_at_import": import_warning,
        "warning_acknowledged": True,
        "import_alignment_mode": "manual_horizontal_crop_pad",
        "x_offset": int(x_offset),
        "alignment_anchor": "bottom_left_initial",
        "horizontal_tolerance": int(horizontal_tolerance),
    }
    with open(metadata_path, "w") as f:
        json.dump(json_ready(metadata_doc), f, indent=2)

    project_dir = get_project_dir(project_root, current_project)
    mask_names = list_mask_names(masks_dir)
    update_project_mask_names(project_root, current_project, mask_names)
    return {
        "project_dir": project_dir,
        "mask_name": final_mask_name,
        "requested_mask_name": str(new_mask_name).strip(),
        "mask_path": final_mask_path,
        "mask_metadata_path": metadata_path,
        "source_project": source_project,
        "source_mask_name": source_mask_name,
        "source_mask_path": compatibility["source_mask_path"],
        "mask_names": mask_names,
        "provenance": metadata_doc,
    }


def save_mask_to_project(
    project_root,
    project_name,
    cube_data,
    waves,
    full_mask,
    raw_file_path=None,
    mask_name="mask",
    mask_metadata=None,
    overwrite=False,
):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    if mask_name is None or str(mask_name).strip() == "":
        raise ValueError("Mask name is empty.")
    if cube_data is None or waves is None or full_mask is None:
        raise ValueError("cube_data, waves, and full_mask must not be None.")

    project_name = str(project_name).strip()
    mask_name = str(mask_name).strip()

    save_project_container(
        project_root=project_root,
        project_name=project_name,
        cube_data=cube_data,
        waves=waves,
        raw_file_path=raw_file_path,
    )
    project_dir = get_project_dir(project_root, project_name)
    masks_dir = get_masks_root(project_root, project_name)
    os.makedirs(masks_dir, exist_ok=True)
    final_mask_name = mask_name if overwrite else _next_available_mask_name(masks_dir, mask_name)
    final_mask_dir = get_mask_dir(project_root, project_name, final_mask_name)
    final_mask_path = get_mask_array_path(project_root, project_name, final_mask_name)
    if overwrite and not os.path.exists(final_mask_path):
        raise FileNotFoundError(f"Mask to update does not exist: {final_mask_path}")
    os.makedirs(final_mask_dir, exist_ok=True)

    np.save(final_mask_path, np.asarray(full_mask).astype(bool))
    metadata_path = None
    if mask_metadata is not None or overwrite:
        metadata_path = get_mask_metadata_path(project_root, project_name, final_mask_name)
        existing_metadata = _read_json_if_present(metadata_path) if overwrite else None
        metadata_doc = dict(json_ready(existing_metadata or {}))
        metadata_doc.update(dict(json_ready(mask_metadata or {})))
        metadata_doc.setdefault("requested_mask_name", mask_name)
        metadata_doc["mask_name"] = final_mask_name
        metadata_doc.setdefault("created_at", get_new_york_timestamp())
        metadata_doc["updated_at"] = get_new_york_timestamp()
        metadata_doc["pixel_count"] = int(np.asarray(full_mask).astype(bool).sum())
        metadata_doc["shape"] = list(np.asarray(full_mask).astype(bool).shape)
        with open(metadata_path, "w") as f:
            json.dump(metadata_doc, f, indent=2)

    mask_names = list_mask_names(masks_dir)
    update_project_mask_names(project_root, project_name, mask_names)

    return {
        "project_dir": project_dir,
        "mask_name": final_mask_name,
        "requested_mask_name": mask_name,
        "mask_path": final_mask_path,
        "mask_metadata_path": metadata_path,
        "mask_names": mask_names,
        "overwritten": bool(overwrite),
    }


def load_existing_mask_dataset(project_root, project_name, mask_name):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    if mask_name is None or str(mask_name).strip() == "":
        raise ValueError("Mask name is empty.")

    project_dir = get_project_dir(project_root, project_name)
    mask_path = get_mask_array_path(project_root, project_name, mask_name)

    if not os.path.exists(project_dir):
        raise FileNotFoundError(f"Project folder not found: {project_dir}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    raw_path = validate_project_raw_path(project_root, project_name)
    cube_data, waves = load_new_raw_dataset(raw_path)
    full_mask = np.load(mask_path).astype(bool)
    return cube_data, waves, full_mask


def save_cluster_artifact_to_project(
    project_root,
    project_name,
    source_scope,
    source_name,
    cluster_state,
    roi_mask,
    cluster_label_map,
    artifact_id=None,
    cluster_mean_spectra=None,
    cluster_mode_spectra=None,
    source_raw_path=None,
    spectra_mode=None,
    extra_metadata=None,
    active_mask_context=None,
    active_mask_origin_map=None,
    active_mask_overlap_mask=None,
    overwrite=False,
):
    from .cluster_store import save_cluster_artifact_to_project as _save_cluster_artifact_to_project

    return _save_cluster_artifact_to_project(
        project_root=project_root,
        project_name=project_name,
        source_scope=source_scope,
        source_name=source_name,
        cluster_state=cluster_state,
        roi_mask=roi_mask,
        cluster_label_map=cluster_label_map,
        artifact_id=artifact_id,
        cluster_mean_spectra=cluster_mean_spectra,
        cluster_mode_spectra=cluster_mode_spectra,
        source_raw_path=source_raw_path,
        spectra_mode=spectra_mode,
        extra_metadata=extra_metadata,
        active_mask_context=active_mask_context,
        active_mask_origin_map=active_mask_origin_map,
        active_mask_overlap_mask=active_mask_overlap_mask,
        overwrite=overwrite,
    )


def list_cluster_artifacts(project_root, project_name, source_scope, source_name=None):
    from .cluster_store import list_cluster_artifacts as _list_cluster_artifacts

    return _list_cluster_artifacts(project_root, project_name, source_scope, source_name)


def load_cluster_artifact(project_root, project_name, source_scope, source_name, artifact_id):
    from .cluster_store import load_cluster_artifact as _load_cluster_artifact

    return _load_cluster_artifact(project_root, project_name, source_scope, source_name, artifact_id)


def list_projects(project_root):
    if not os.path.exists(project_root):
        return []
    return sorted(name for name in os.listdir(project_root) if os.path.isdir(os.path.join(project_root, name)))


def list_masks(project_root, project_name):
    if project_name is None or str(project_name).strip() == "":
        return []
    masks_dir = get_masks_root(project_root, project_name)
    return list_mask_names(masks_dir)
