"""Cluster artifact persistence helpers."""

from __future__ import annotations

import json
import os

import numpy as np

from .project_paths import (
    get_canonical_cluster_artifacts_root,
    get_cluster_artifact_dir,
    get_new_york_timestamp,
    json_ready,
    normalize_cluster_scope,
    sanitize_name,
)


CLUSTER_METADATA_FILENAME = "metadata.json"


def _cluster_metadata_path(artifact_dir):
    return os.path.join(artifact_dir, CLUSTER_METADATA_FILENAME)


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
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    if cluster_state is None:
        raise ValueError("cluster_state must not be None.")
    if roi_mask is None or cluster_label_map is None:
        raise ValueError("roi_mask and cluster_label_map must not be None.")

    project_name = str(project_name).strip()
    original_source_scope, original_source_name = normalize_cluster_scope(source_scope, source_name)
    generated_id = artifact_id or f"cluster_{get_new_york_timestamp()}"
    artifact_id = sanitize_name(generated_id, default="cluster_artifact")
    artifact_dir = get_cluster_artifact_dir(project_root, project_name, original_source_scope, original_source_name, artifact_id)
    if os.path.exists(artifact_dir) and not overwrite:
        raise FileExistsError(f"Cluster artifact already exists: {artifact_dir}")
    if overwrite and not os.path.exists(artifact_dir):
        raise FileNotFoundError(f"Cluster artifact to update does not exist: {artifact_dir}")

    source_scope, source_name = original_source_scope, original_source_name
    os.makedirs(artifact_dir, exist_ok=bool(overwrite))

    roi_mask_arr = np.asarray(roi_mask).astype(bool)
    label_map_arr = np.asarray(cluster_label_map).astype(np.int32)

    np.save(os.path.join(artifact_dir, "roi_mask.npy"), roi_mask_arr)
    np.save(os.path.join(artifact_dir, "cluster_leaf_map.npy"), label_map_arr)
    if cluster_mean_spectra is not None:
        np.save(os.path.join(artifact_dir, "cluster_mean_spectra.npy"), np.asarray(cluster_mean_spectra))
    elif overwrite:
        mean_path = os.path.join(artifact_dir, "cluster_mean_spectra.npy")
        if os.path.exists(mean_path):
            os.remove(mean_path)
    if cluster_mode_spectra is not None:
        np.save(os.path.join(artifact_dir, "cluster_mode_spectra.npy"), np.asarray(cluster_mode_spectra))
    elif overwrite:
        mode_path = os.path.join(artifact_dir, "cluster_mode_spectra.npy")
        if os.path.exists(mode_path):
            os.remove(mode_path)
    if active_mask_origin_map is not None:
        np.save(os.path.join(artifact_dir, "active_mask_origin_map.npy"), np.asarray(active_mask_origin_map).astype(np.int32))
    elif overwrite:
        origin_map_path = os.path.join(artifact_dir, "active_mask_origin_map.npy")
        if os.path.exists(origin_map_path):
            os.remove(origin_map_path)
    if active_mask_overlap_mask is not None:
        np.save(os.path.join(artifact_dir, "active_mask_overlap_mask.npy"), np.asarray(active_mask_overlap_mask).astype(bool))
    elif overwrite:
        overlap_mask_path = os.path.join(artifact_dir, "active_mask_overlap_mask.npy")
        if os.path.exists(overlap_mask_path):
            os.remove(overlap_mask_path)

    state_doc = dict(cluster_state)
    state_doc["schema_version"] = int(state_doc.get("schema_version", 2))
    state_doc.pop("roi_mask", None)
    state_doc.pop("cluster_leaf_map", None)
    with open(os.path.join(artifact_dir, "cluster_state.json"), "w") as f:
        json.dump(json_ready(state_doc), f, indent=2)

    active_cluster_ids = [int(v) for v in state_doc.get("active_cluster_ids", [])]
    visible_cluster_ids = [int(v) for v in state_doc.get("visible_cluster_ids", [])]
    analysis_cluster_ids = [int(v) for v in state_doc.get("analysis_cluster_ids", [])]
    cluster_pixel_counts = {
        int(cluster_id): int((label_map_arr == int(cluster_id)).sum())
        for cluster_id in active_cluster_ids
    }

    parent_type = "whole_image" if source_scope == "whole_image" else "mask"
    if active_mask_context and int((active_mask_context or {}).get("active_mask_count", 0) or 0) > 1:
        parent_type = "active_mask_group"
    existing_created_at = None
    existing_metadata_path = _cluster_metadata_path(artifact_dir)
    if overwrite and os.path.exists(existing_metadata_path):
        try:
            with open(existing_metadata_path, "r") as f:
                existing_created_at = (json.load(f) or {}).get("created_at")
        except Exception:
            existing_created_at = None
    now = get_new_york_timestamp()
    metadata = {
        "artifact_id": artifact_id,
        "kind": "cluster_artifact",
        "schema_version": 2,
        "clustering_method": state_doc.get("clustering_method", "kmeans"),
        "normalization_used": state_doc.get("normalization_used", state_doc.get("normalize")),
        "clustering_parameters": json_ready(dict(state_doc.get("clustering_parameters") or {})),
        "created_at": existing_created_at or now,
        "updated_at": now,
        "project_name": project_name,
        "parent": {
            "type": parent_type,
            "source_scope": source_scope,
            "source_name": source_name,
            "mask_name": source_name if source_scope == "mask" else None,
            "active_mask_context": active_mask_context,
        },
        "source": {
            "raw_file_path": source_raw_path,
            "spectra_mode": spectra_mode,
        },
        "state_summary": {
            "active_cluster_ids": active_cluster_ids,
            "visible_cluster_ids": visible_cluster_ids,
            "analysis_cluster_ids": analysis_cluster_ids,
            "operation_count": len(state_doc.get("operations", []) or []),
            "working_subset_source": state_doc.get("working_subset_source"),
        },
        "stats": {
            "roi_pixels": int(roi_mask_arr.sum()),
            "labeled_pixels": int((label_map_arr >= 0).sum()),
            "cluster_pixel_counts": cluster_pixel_counts,
        },
        "files": {
            "cluster_state": "cluster_state.json",
            "cluster_leaf_map": "cluster_leaf_map.npy",
            "roi_mask": "roi_mask.npy",
            "cluster_mean_spectra": "cluster_mean_spectra.npy" if cluster_mean_spectra is not None else None,
            "cluster_mode_spectra": "cluster_mode_spectra.npy" if cluster_mode_spectra is not None else None,
            "active_mask_origin_map": "active_mask_origin_map.npy" if active_mask_origin_map is not None else None,
            "active_mask_overlap_mask": "active_mask_overlap_mask.npy" if active_mask_overlap_mask is not None else None,
        },
        "provenance": json_ready({
            "created_from_artifact_id": (extra_metadata or {}).get("created_from_artifact_id"),
            "save_mode": "update" if overwrite else "create",
            "operations": list(state_doc.get("operations", []) or []),
        }),
        "metadata": json_ready(dict(extra_metadata or {})),
    }
    with open(_cluster_metadata_path(artifact_dir), "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "artifact_id": artifact_id,
        "artifact_dir": artifact_dir,
        "metadata_path": _cluster_metadata_path(artifact_dir),
        "source_scope": source_scope,
        "source_name": source_name,
    }


def _collect_cluster_artifacts_from_root(artifacts, artifacts_root):
    if not os.path.exists(artifacts_root):
        return
    for entry in sorted(os.listdir(artifacts_root)):
        artifact_dir = os.path.join(artifacts_root, entry)
        if not os.path.isdir(artifact_dir):
            continue
        metadata_path = _cluster_metadata_path(artifact_dir)
        if not os.path.exists(metadata_path):
            continue
        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
        except Exception:
            metadata = {}
        artifact_id = str(metadata.get("artifact_id") or entry)
        created_at = str(metadata.get("created_at") or "")
        label = artifact_id
        if created_at and created_at not in artifact_id:
            label = f"{artifact_id} ({created_at})"
        artifacts.append({
            "artifact_id": artifact_id,
            "label": label,
            "created_at": created_at,
            "artifact_dir": artifact_dir,
            "metadata": metadata,
            "manifest": metadata,
        })


def list_cluster_artifacts(project_root, project_name, source_scope, source_name=None):
    project_name = str(project_name or "").strip()
    if not project_name:
        return []

    artifacts = []
    _collect_cluster_artifacts_from_root(
        artifacts,
        get_canonical_cluster_artifacts_root(project_root, project_name),
    )
    return artifacts


def load_cluster_artifact(project_root, project_name, source_scope, source_name, artifact_id):
    artifact_dir = get_cluster_artifact_dir(project_root, project_name, "whole_image", None, artifact_id)
    if not os.path.exists(artifact_dir):
        raise FileNotFoundError(f"Cluster artifact not found: {artifact_dir}")

    metadata_path = _cluster_metadata_path(artifact_dir)
    state_path = os.path.join(artifact_dir, "cluster_state.json")
    roi_mask_path = os.path.join(artifact_dir, "roi_mask.npy")
    leaf_map_path = os.path.join(artifact_dir, "cluster_leaf_map.npy")
    if not (os.path.exists(metadata_path) and os.path.exists(state_path) and os.path.exists(roi_mask_path) and os.path.exists(leaf_map_path)):
        raise FileNotFoundError("Cluster artifact is incomplete. Expected metadata/state/roi/leaf-map files.")

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    with open(state_path, "r") as f:
        cluster_state = json.load(f)

    mean_spectra = None
    mode_spectra = None
    mean_path = os.path.join(artifact_dir, "cluster_mean_spectra.npy")
    mode_path = os.path.join(artifact_dir, "cluster_mode_spectra.npy")
    if os.path.exists(mean_path):
        mean_spectra = np.load(mean_path)
    if os.path.exists(mode_path):
        mode_spectra = np.load(mode_path)
    active_mask_origin_map = None
    active_mask_overlap_mask = None
    origin_map_path = os.path.join(artifact_dir, "active_mask_origin_map.npy")
    overlap_mask_path = os.path.join(artifact_dir, "active_mask_overlap_mask.npy")
    if os.path.exists(origin_map_path):
        active_mask_origin_map = np.load(origin_map_path).astype(int)
    if os.path.exists(overlap_mask_path):
        active_mask_overlap_mask = np.load(overlap_mask_path).astype(bool)

    parent = metadata.get("parent") or {}
    source_scope = parent.get("source_scope") or metadata.get("source_scope") or "whole_image"
    source_name = parent.get("source_name") or metadata.get("source_name")

    return {
        "artifact_dir": artifact_dir,
        "artifact_id": metadata.get("artifact_id", artifact_id),
        "metadata": metadata,
        "manifest": metadata,
        "roi_mask": np.load(roi_mask_path).astype(bool),
        "cluster_label_map": np.load(leaf_map_path).astype(int),
        "cluster_state": cluster_state,
        "selected_clusters": [int(v) for v in cluster_state.get("analysis_cluster_ids", [])],
        "cluster_names": [
            cluster_state.get("clusters", {}).get(str(cluster_id), {}).get("name", f"Cluster {cluster_id}")
            for cluster_id in cluster_state.get("working_cluster_ids", [])
        ],
        "cluster_metadata": {
            "schema_version": cluster_state.get("schema_version", 2),
            "clustering_method": cluster_state.get("clustering_method") or metadata.get("clustering_method") or "kmeans",
            "normalization_used": cluster_state.get("normalization_used", metadata.get("normalization_used")),
            "clustering_parameters": cluster_state.get("clustering_parameters") or metadata.get("clustering_parameters") or {},
            "metadata": metadata,
            "manifest": metadata,
        },
        "cluster_mean_spectra": mean_spectra,
        "cluster_mode_spectra": mode_spectra,
        "source_scope": source_scope,
        "source_name": source_name,
        "active_mask_context": parent.get("active_mask_context") or (metadata.get("metadata") or {}).get("active_mask_context"),
        "active_mask_origin_map": active_mask_origin_map,
        "active_mask_overlap_mask": active_mask_overlap_mask,
    }
