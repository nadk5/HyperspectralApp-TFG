"""Helpers for temporary multi-mask activation.

Saved masks remain independent project artifacts.  These helpers only build a
session-level joint mask plus provenance maps for preparation and analysis.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from storage.mask_store import list_masks_for_project
from storage.project_paths import get_mask_array_path


INACTIVE_ORIGIN_LABEL = -1
OVERLAP_ORIGIN_LABEL = -2


def load_project_mask(project_root: str, project_name: str, mask_name: str) -> dict[str, Any]:
    mask_name = str(mask_name or "").strip()
    if not mask_name:
        raise ValueError("Mask name is empty.")
    mask_path = get_mask_array_path(project_root, project_name, mask_name)
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")
    mask_array = np.load(mask_path).astype(bool)
    descriptors = {
        item["mask_name"]: item
        for item in list_masks_for_project(project_root, project_name)
    }
    descriptor = dict(descriptors.get(mask_name) or {})
    return {
        "name": mask_name,
        "mask_name": mask_name,
        "path": mask_path,
        "mask_array": mask_array,
        "metadata": dict(descriptor.get("metadata") or {}),
        "pixel_count": int(mask_array.sum()),
        "shape": list(mask_array.shape),
    }


def load_active_masks_from_project(
    project_root: str,
    project_name: str,
    mask_names: list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    names = []
    seen = set()
    for mask_name in mask_names or []:
        name = str(mask_name or "").strip()
        if not name or name in seen:
            continue
        names.append(name)
        seen.add(name)
    if not names:
        raise ValueError("Select at least one mask to activate.")
    return [load_project_mask(project_root, project_name, name) for name in names]


def validate_active_masks_compatible(active_masks, image_shape=None) -> tuple[int, int]:
    masks = list(active_masks or [])
    if not masks:
        raise ValueError("No active masks were provided.")
    expected_shape = tuple(image_shape) if image_shape is not None else tuple(np.asarray(masks[0]["mask_array"]).shape)
    for item in masks:
        mask = np.asarray(item.get("mask_array")).astype(bool)
        if mask.ndim != 2:
            raise ValueError(f"Mask '{item.get('name')}' is not a 2D boolean mask.")
        if tuple(mask.shape) != expected_shape:
            raise ValueError(f"Mask '{item.get('name')}' shape {tuple(mask.shape)} does not match image shape {expected_shape}.")
        if not mask.any():
            raise ValueError(f"Mask '{item.get('name')}' is empty.")
    return expected_shape


def detect_mask_overlaps(active_masks) -> dict[str, Any]:
    masks = [np.asarray(item.get("mask_array")).astype(bool) for item in active_masks or []]
    if not masks:
        return {"overlap_pixel_count": 0, "overlap_mask": None, "overlap_pairs": []}
    stack = np.stack(masks, axis=0)
    overlap_mask = stack.sum(axis=0) > 1
    overlap_pairs = []
    names = [str(item.get("name") or item.get("mask_name") or f"mask_{idx}") for idx, item in enumerate(active_masks)]
    for left_idx in range(len(masks)):
        for right_idx in range(left_idx + 1, len(masks)):
            count = int(np.logical_and(masks[left_idx], masks[right_idx]).sum())
            if count > 0:
                overlap_pairs.append({
                    "left": names[left_idx],
                    "right": names[right_idx],
                    "pixel_count": count,
                })
    return {
        "overlap_pixel_count": int(overlap_mask.sum()),
        "overlap_mask": overlap_mask,
        "overlap_pairs": overlap_pairs,
    }


def build_joint_mask(active_masks) -> np.ndarray:
    masks = [np.asarray(item.get("mask_array")).astype(bool) for item in active_masks or []]
    if not masks:
        raise ValueError("No active masks were provided.")
    joint = np.zeros_like(masks[0], dtype=bool)
    for mask in masks:
        joint |= mask
    return joint


def build_mask_origin_map(active_masks) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    masks = [np.asarray(item.get("mask_array")).astype(bool) for item in active_masks or []]
    if not masks:
        raise ValueError("No active masks were provided.")
    stack = np.stack(masks, axis=0)
    contributor_count = stack.sum(axis=0)
    origin_map = np.full(masks[0].shape, INACTIVE_ORIGIN_LABEL, dtype=np.int32)
    labels = []
    for idx, item in enumerate(active_masks):
        mask_name = str(item.get("name") or item.get("mask_name") or f"mask_{idx}")
        labels.append({
            "origin_label": int(idx),
            "mask_name": mask_name,
            "pixel_count": int(masks[idx].sum()),
            "path": item.get("path"),
            "metadata": dict(item.get("metadata") or {}),
        })
        origin_map[(contributor_count == 1) & stack[idx]] = int(idx)
    overlap_mask = contributor_count > 1
    origin_map[overlap_mask] = OVERLAP_ORIGIN_LABEL
    return origin_map, labels, overlap_mask


def build_active_mask_selection(
    active_masks,
    *,
    image_shape=None,
    raw_file_path=None,
    project_name=None,
) -> dict[str, Any]:
    shape = validate_active_masks_compatible(active_masks, image_shape=image_shape)
    masks = []
    for idx, item in enumerate(active_masks):
        copied = dict(item)
        copied["mask_array"] = np.asarray(item["mask_array"]).astype(bool).copy()
        copied["origin_label"] = int(idx)
        masks.append(copied)
    joint_mask = build_joint_mask(masks)
    origin_map, origin_labels, overlap_mask = build_mask_origin_map(masks)
    overlap_info = detect_mask_overlaps(masks)
    active_names = [str(item.get("name") or item.get("mask_name")) for item in masks]
    context = {
        "schema_version": 1,
        "selection_kind": "active_masks",
        "computational_domain": "joint_mask" if len(masks) > 1 else "single_mask",
        "project_name": project_name,
        "raw_file_path": raw_file_path,
        "active_mask_names": active_names,
        "active_mask_count": int(len(masks)),
        "joint_pixel_count": int(joint_mask.sum()),
        "image_shape": list(shape),
        "origin_labels": origin_labels,
        "overlap": {
            "has_overlap": bool(overlap_info["overlap_pixel_count"] > 0),
            "overlap_pixel_count": int(overlap_info["overlap_pixel_count"]),
            "overlap_pairs": list(overlap_info.get("overlap_pairs") or []),
            "origin_label": int(OVERLAP_ORIGIN_LABEL),
        },
        "inactive_origin_label": int(INACTIVE_ORIGIN_LABEL),
        "overlap_origin_label": int(OVERLAP_ORIGIN_LABEL),
    }
    return {
        "active_masks": {item["name"]: item for item in masks},
        "active_joint_mask": joint_mask,
        "active_mask_origin_map": origin_map,
        "active_mask_overlap_mask": overlap_mask,
        "active_mask_context": context,
    }


def summarize_clusters_by_source_mask(cluster_label_map, origin_map, *, origin_labels=None, cluster_ids=None):
    label_map = np.asarray(cluster_label_map).astype(int)
    origins = np.asarray(origin_map).astype(int)
    if label_map.shape != origins.shape:
        raise ValueError("cluster_label_map and origin_map must have the same shape.")
    valid_clusters = label_map >= 0
    if cluster_ids is None:
        cluster_ids = sorted(int(v) for v in np.unique(label_map[valid_clusters]))
    label_lookup = {
        int(item.get("origin_label")): str(item.get("mask_name"))
        for item in (origin_labels or [])
        if item.get("origin_label") is not None
    }
    rows = []
    source_labels = sorted(int(v) for v in np.unique(origins[valid_clusters]))
    for source_label in source_labels:
        if source_label == INACTIVE_ORIGIN_LABEL:
            continue
        if source_label == OVERLAP_ORIGIN_LABEL:
            source_name = "__overlap__"
        else:
            source_name = label_lookup.get(source_label, f"mask_{source_label}")
        source_mask = valid_clusters & (origins == source_label)
        source_total = int(source_mask.sum())
        for cluster_id in cluster_ids:
            pixel_count = int((source_mask & (label_map == int(cluster_id))).sum())
            rows.append({
                "source_label": int(source_label),
                "source_mask": source_name,
                "cluster_id": int(cluster_id),
                "pixel_count": pixel_count,
                "source_pixel_count": source_total,
                "source_fraction": float(pixel_count / source_total) if source_total else 0.0,
            })
    return rows


__all__ = [
    "INACTIVE_ORIGIN_LABEL",
    "OVERLAP_ORIGIN_LABEL",
    "build_active_mask_selection",
    "build_joint_mask",
    "build_mask_origin_map",
    "detect_mask_overlaps",
    "load_active_masks_from_project",
    "load_project_mask",
    "summarize_clusters_by_source_mask",
    "validate_active_masks_compatible",
]
