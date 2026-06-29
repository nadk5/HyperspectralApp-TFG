"""Project asset registry and dependency indexing helpers."""

from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any

from .project_paths import (
    get_analysis_runs_root,
    get_clusters_root,
    get_mask_array_path,
    get_mask_metadata_path,
    get_masks_root,
    get_new_york_timestamp,
    get_project_dir,
    get_project_manifest_path,
    json_ready,
    list_mask_names,
    sanitize_name,
)
from .project_store import load_project_manifest
from .mask_store import list_projects


ASSET_REGISTRY_FILENAME = "assets.json"
ASSET_SCHEMA_VERSION = 1
ASSET_KINDS = ("masks", "clusters", "analysis_runs", "exports")
SINGULAR_KIND = {
    "masks": "mask",
    "clusters": "cluster",
    "analysis_runs": "analysis_run",
    "exports": "export",
}
PROJECT_ARCHIVE_FILENAME = "project_status.json"
TIMING_ENV_VAR = "HYPERSPECTRAL_TIMING"


def _timing_enabled() -> bool:
    return str(os.environ.get(TIMING_ENV_VAR, "")).strip().lower() in {"1", "true", "yes", "on"}


def _log_timing(label: str, start: float) -> None:
    if _timing_enabled():
        print(f"[timing] {label}: {time.perf_counter() - start:.3f}s")


def get_project_assets_path(project_root: str, project_name: str) -> str:
    return os.path.join(get_project_dir(project_root, project_name), ASSET_REGISTRY_FILENAME)


def get_project_status_path(project_root: str, project_name: str) -> str:
    return os.path.join(get_project_dir(project_root, project_name), PROJECT_ARCHIVE_FILENAME)


def _empty_registry(project_name: str | None = None) -> dict[str, Any]:
    return {
        "schema_version": ASSET_SCHEMA_VERSION,
        "project_name": project_name,
        "updated_at": get_new_york_timestamp(),
        "assets": {kind: {} for kind in ASSET_KINDS},
    }


def _read_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def _read_json_if_present(path: str) -> Any:
    if not os.path.exists(path):
        return None
    try:
        return _read_json(path)
    except Exception:
        return None


def _write_json(path: str, document: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(json_ready(document), f, indent=2)


def _remove_file_if_present(path: str) -> None:
    if not os.path.exists(path):
        return
    try:
        os.chmod(path, 0o666)
    except OSError:
        pass
    try:
        os.remove(path)
    except OSError:
        pass


def _normalize_registry(registry: dict[str, Any] | None, project_name: str) -> dict[str, Any]:
    normalized = _empty_registry(project_name)
    if isinstance(registry, dict):
        normalized.update({k: v for k, v in registry.items() if k != "assets"})
        assets = registry.get("assets")
        if isinstance(assets, dict):
            normalized["assets"] = {kind: dict(assets.get(kind) or {}) for kind in ASSET_KINDS}
    normalized["schema_version"] = ASSET_SCHEMA_VERSION
    normalized["project_name"] = project_name
    return normalized


def _load_project_status(project_root: str, project_name: str) -> dict[str, Any]:
    status = _read_json_if_present(get_project_status_path(project_root, project_name))
    if not isinstance(status, dict):
        status = {}
    status.setdefault("status", "active")
    return status


def _save_project_status(project_root: str, project_name: str, status: dict[str, Any]) -> dict[str, Any]:
    status_doc = dict(status or {})
    status_doc.setdefault("schema_version", 1)
    status_doc.setdefault("project_name", project_name)
    status_doc.setdefault("status", "active")
    status_doc["updated_at"] = get_new_york_timestamp()
    _write_json(get_project_status_path(project_root, project_name), status_doc)
    return status_doc


def _asset_id(kind: str, legacy_key: str) -> str:
    prefix = SINGULAR_KIND[kind]
    return f"{prefix}_{sanitize_name(legacy_key, default=prefix)}"


def _file_mtime(path: str) -> str | None:
    if not path or not os.path.exists(path):
        return None
    try:
        return str(os.path.getmtime(path))
    except OSError:
        return None


def _add_or_update_asset(
    registry: dict[str, Any],
    kind: str,
    legacy_key: str,
    *,
    name: str | None = None,
    files: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    physical_status: str = "active",
) -> str:
    asset_id = _asset_id(kind, legacy_key)
    assets = registry["assets"].setdefault(kind, {})
    existing = dict(assets.get(asset_id) or {})
    now = get_new_york_timestamp()
    existing_status = existing.get("status")
    status = existing_status or physical_status
    if existing_status == "deleted":
        status = "deleted"
    elif physical_status == "missing":
        status = "missing"
    elif status == "missing":
        status = "active"
    asset = {
        "id": asset_id,
        "legacy_key": legacy_key,
        "name": existing.get("name") or name or legacy_key,
        "kind": SINGULAR_KIND[kind],
        "status": status,
        "created_at": existing.get("created_at") or (metadata or {}).get("created_at") or now,
        "updated_at": existing.get("updated_at") or (metadata or {}).get("updated_at") or now,
        "deleted_at": existing.get("deleted_at"),
        "files": dict(files or existing.get("files") or {}),
        "depends_on": [],
        "used_by": [],
        "warnings": [],
        "metadata": dict(metadata or existing.get("metadata") or {}),
    }
    assets[asset_id] = asset
    return asset_id


def _relative(project_dir: str, path: str | None) -> str | None:
    if not path:
        return None
    try:
        return os.path.relpath(path, project_dir)
    except ValueError:
        return path


def _scan_masks(project_root: str, project_name: str, registry: dict[str, Any]) -> None:
    project_dir = get_project_dir(project_root, project_name)
    masks_dir = get_masks_root(project_root, project_name)
    seen = set()
    for mask_name in list_mask_names(masks_dir):
        mask_path = get_mask_array_path(project_root, project_name, mask_name)
        metadata_path = get_mask_metadata_path(project_root, project_name, mask_name)
        metadata = _read_json_if_present(metadata_path) or {}
        files = {
            "mask": _relative(project_dir, mask_path),
            "metadata": _relative(project_dir, metadata_path) if os.path.exists(metadata_path) else None,
        }
        seen.add(_asset_id("masks", mask_name))
        _add_or_update_asset(
            registry,
            "masks",
            mask_name,
            name=metadata.get("name") or metadata.get("display_name") or metadata.get("mask_name") or mask_name,
            files=files,
            metadata={
                "pixel_count": metadata.get("pixel_count"),
                "shape": metadata.get("shape"),
                "source_type": metadata.get("source_type") or metadata.get("creation_method"),
                "file_mtime": _file_mtime(mask_path),
            },
        )
    _mark_unseen_missing(registry, "masks", seen)


def _scan_clusters(project_root: str, project_name: str, registry: dict[str, Any]) -> None:
    project_dir = get_project_dir(project_root, project_name)
    clusters_root = get_clusters_root(project_root, project_name)
    seen = set()
    if os.path.exists(clusters_root):
        for entry in sorted(os.listdir(clusters_root)):
            artifact_dir = os.path.join(clusters_root, entry)
            if not os.path.isdir(artifact_dir):
                continue
            metadata_path = os.path.join(artifact_dir, "metadata.json")
            state_path = os.path.join(artifact_dir, "cluster_state.json")
            metadata_doc = _read_json_if_present(metadata_path) or {}
            parent = metadata_doc.get("parent") or {}
            artifact_id = str(metadata_doc.get("artifact_id") or entry)
            seen.add(_asset_id("clusters", artifact_id))
            files = {
                "root": _relative(project_dir, artifact_dir),
                "metadata": _relative(project_dir, metadata_path) if os.path.exists(metadata_path) else None,
                "cluster_state": _relative(project_dir, state_path) if os.path.exists(state_path) else None,
                "cluster_leaf_map": _relative(project_dir, os.path.join(artifact_dir, "cluster_leaf_map.npy")),
                "roi_mask": _relative(project_dir, os.path.join(artifact_dir, "roi_mask.npy")),
            }
            _add_or_update_asset(
                registry,
                "clusters",
                artifact_id,
                name=metadata_doc.get("name") or metadata_doc.get("display_name") or artifact_id,
                files=files,
                metadata={
                    "source_scope": parent.get("source_scope") or metadata_doc.get("source_scope"),
                    "source_name": parent.get("source_name") or metadata_doc.get("source_name"),
                    "parent": parent,
                    "created_at": metadata_doc.get("created_at"),
                    "updated_at": metadata_doc.get("updated_at"),
                    "state_summary": metadata_doc.get("state_summary"),
                    "stats": metadata_doc.get("stats"),
                    "file_mtime": _file_mtime(metadata_path),
                },
                physical_status="active" if os.path.exists(metadata_path) else "missing",
            )
    _mark_unseen_missing(registry, "clusters", seen)


def _scan_analysis_runs(project_root: str, project_name: str, registry: dict[str, Any]) -> None:
    project_dir = get_project_dir(project_root, project_name)
    analyses_root = get_analysis_runs_root(project_root, project_name)
    seen = set()
    if os.path.exists(analyses_root):
        for entry in sorted(os.listdir(analyses_root)):
            run_dir = os.path.join(analyses_root, entry)
            if not os.path.isdir(run_dir):
                continue
            metadata_path = os.path.join(run_dir, "metadata.json")
            summary_path = os.path.join(run_dir, "summary.json")
            context_path = os.path.join(run_dir, "context.json")
            metadata = _read_json_if_present(metadata_path) or {}
            run_id = str(metadata.get("run_id") or entry)
            seen.add(_asset_id("analysis_runs", entry))
            report_files = _list_report_files(run_dir)
            files = {
                "root": _relative(project_dir, run_dir),
                "metadata": _relative(project_dir, metadata_path) if os.path.exists(metadata_path) else None,
                "summary": _relative(project_dir, summary_path) if os.path.exists(summary_path) else None,
                "context": _relative(project_dir, context_path) if os.path.exists(context_path) else None,
                "figures": _relative(project_dir, os.path.join(run_dir, "figures")),
                "tables": _relative(project_dir, os.path.join(run_dir, "tables")),
                "dependencies": _relative(project_dir, os.path.join(run_dir, "dependencies")),
                "reports": [_relative(project_dir, path) for path in report_files],
            }
            _add_or_update_asset(
                registry,
                "analysis_runs",
                entry,
                name=metadata.get("name") or metadata.get("display_name") or run_id,
                files=files,
                metadata={
                    "run_id": run_id,
                    "mask_name": metadata.get("mask_name"),
                    "spectra_source": metadata.get("spectra_source"),
                    "selected_analyses": metadata.get("selected_analyses"),
                    "saved_at": metadata.get("saved_at"),
                    "area_mode": metadata.get("area_mode"),
                    "analysis_input": metadata.get("analysis_input"),
                    "snapshot": _snapshot_status(run_dir),
                    "file_mtime": _file_mtime(metadata_path),
                },
                physical_status="active" if os.path.exists(metadata_path) else "missing",
            )
            _scan_exports_for_run(registry, project_dir, entry, report_files)
    _mark_unseen_missing(registry, "analysis_runs", seen)


def _scan_exports_for_run(registry: dict[str, Any], project_dir: str, run_id: str, report_files: list[str]) -> None:
    for report_path in report_files:
        legacy_key = f"{run_id}_{os.path.basename(report_path)}"
        _add_or_update_asset(
            registry,
            "exports",
            legacy_key,
            name=os.path.basename(report_path),
            files={"report": _relative(project_dir, report_path)},
            metadata={"run_id": run_id, "file_mtime": _file_mtime(report_path)},
        )


def _mark_unseen_missing(registry: dict[str, Any], kind: str, seen: set[str]) -> None:
    for asset_id, asset in list((registry.get("assets", {}).get(kind) or {}).items()):
        if asset_id not in seen:
            if asset.get("status") == "deleted":
                continue
            asset["status"] = "missing"
            warnings = list(asset.get("warnings") or [])
            if "Physical files are missing." not in warnings:
                warnings.append("Physical files are missing.")
            asset["warnings"] = warnings


def _list_report_files(run_dir: str) -> list[str]:
    report_dir = os.path.join(run_dir, "report")
    if not os.path.exists(report_dir):
        return []
    return [
        os.path.join(report_dir, name)
        for name in sorted(os.listdir(report_dir))
        if name.lower().endswith(".pdf")
    ]


def _snapshot_status(run_dir: str) -> dict[str, bool]:
    dependencies_dir = os.path.join(run_dir, "dependencies")
    return {
        "analysis_mask": os.path.exists(os.path.join(dependencies_dir, "masks", "analysis_mask.npy")),
        "region_masks": os.path.exists(os.path.join(dependencies_dir, "region_masks.npz")),
        "cluster_dependency": os.path.exists(os.path.join(dependencies_dir, "clusters", "cluster_region_dependency.json")),
        "figures": os.path.isdir(os.path.join(run_dir, "figures")) and bool(os.listdir(os.path.join(run_dir, "figures"))),
        "tables": os.path.isdir(os.path.join(run_dir, "tables")) and bool(os.listdir(os.path.join(run_dir, "tables"))),
        "reports": bool(_list_report_files(run_dir)),
    }


def _project_modified_at(project_dir: str) -> str | None:
    newest = None
    if not os.path.exists(project_dir):
        return None
    for root, _dirs, files in os.walk(project_dir):
        for filename in files:
            path = os.path.join(root, filename)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            newest = mtime if newest is None else max(newest, mtime)
    return str(newest) if newest is not None else _file_mtime(project_dir)


def _find_project_thumbnail(project_root: str, project_name: str, registry: dict[str, Any]) -> str | None:
    project_dir = get_project_dir(project_root, project_name)
    for filename in ("project_thumbnail.png", "thumbnail.png"):
        candidate = os.path.join(project_dir, filename)
        if os.path.exists(candidate):
            return candidate
    analyses_root = get_analysis_runs_root(project_root, project_name)
    if os.path.exists(analyses_root):
        for run_name in sorted(os.listdir(analyses_root)):
            figures_dir = os.path.join(analyses_root, run_name, "figures")
            if not os.path.isdir(figures_dir):
                continue
            for figure_name in sorted(os.listdir(figures_dir)):
                if figure_name.lower().endswith(".png"):
                    return os.path.join(figures_dir, figure_name)
    return None


def _project_counts(registry: dict[str, Any]) -> dict[str, int]:
    return {
        kind: sum(1 for asset in (registry.get("assets", {}).get(kind) or {}).values() if asset.get("status") == "active")
        for kind in ASSET_KINDS
    }


def _project_warning_count(registry: dict[str, Any], raw_path_exists: bool) -> int:
    warning_count = 0 if raw_path_exists else 1
    for kind in ASSET_KINDS:
        for asset in (registry.get("assets", {}).get(kind) or {}).values():
            warning_count += len(asset.get("warnings") or [])
            if asset.get("status") == "missing":
                warning_count += 1
    return warning_count


def list_project_catalog(project_root: str, *, include_archived: bool = True) -> list[dict[str, Any]]:
    catalog = []
    for project_name in list_projects(project_root):
        project_dir = get_project_dir(project_root, project_name)
        status_doc = _load_project_status(project_root, project_name)
        status = status_doc.get("status") or "active"
        if status == "archived" and not include_archived:
            continue
        try:
            registry = load_project_assets(project_root, project_name)
        except Exception:
            registry = _empty_registry(project_name)
            registry["project_manifest_error"] = "Could not load project assets."
        manifest = registry.get("project_manifest") or {}
        raw_data = manifest.get("raw_data") or {}
        raw_path = raw_data.get("original_path")
        raw_path_exists = bool(raw_path and os.path.exists(os.path.expanduser(str(raw_path))))
        counts = _project_counts(registry)
        catalog.append({
            "project_name": project_name,
            "display_name": status_doc.get("display_name") or project_name,
            "status": status,
            "created_at": manifest.get("created_at") or status_doc.get("created_at"),
            "updated_at": manifest.get("updated_at") or status_doc.get("updated_at") or _project_modified_at(project_dir),
            "dataset_name": raw_data.get("dataset_name") or os.path.basename(str(raw_path or "")) or "n/a",
            "raw_path": raw_path,
            "raw_path_exists": raw_path_exists,
            "thumbnail_path": _find_project_thumbnail(project_root, project_name, registry),
            "counts": {
                "masks": counts.get("masks", 0),
                "clusters": counts.get("clusters", 0),
                "analysis_runs": counts.get("analysis_runs", 0),
                "reports": counts.get("exports", 0),
                "exports": counts.get("exports", 0),
            },
            "warning_count": _project_warning_count(registry, raw_path_exists),
            "registry": registry,
        })
    return sorted(catalog, key=lambda item: str(item.get("display_name") or item.get("project_name")).lower())


def _quick_project_counts(project_dir: str) -> dict[str, int]:
    roots = {
        "masks": os.path.join(project_dir, "masks"),
        "clusters": os.path.join(project_dir, "clusters"),
        "analysis_runs": os.path.join(project_dir, "analyses"),
    }
    counts = {}
    for key, root in roots.items():
        if not os.path.isdir(root):
            counts[key] = 0
            continue
        try:
            if key == "masks":
                counts[key] = len(list_mask_names(root))
            else:
                counts[key] = sum(1 for name in os.listdir(root) if os.path.isdir(os.path.join(root, name)))
        except OSError:
            counts[key] = 0
    counts["exports"] = 0
    counts["reports"] = 0
    return counts


def _project_manifest_summary(project_root: str, project_name: str) -> tuple[dict[str, Any], str | None]:
    manifest_path = get_project_manifest_path(project_root, project_name)
    manifest = _read_json_if_present(manifest_path)
    if not isinstance(manifest, dict):
        return {}, "Project manifest is missing or unreadable."
    return manifest, None


def list_project_catalog_lightweight(project_root: str, *, include_archived: bool = True) -> list[dict[str, Any]]:
    """Return folder-level project summaries without scanning assets/dependencies."""

    start = time.perf_counter()
    catalog = []
    for project_name in list_projects(project_root):
        project_dir = get_project_dir(project_root, project_name)
        status_doc = _load_project_status(project_root, project_name)
        status = status_doc.get("status") or "active"
        if status == "archived" and not include_archived:
            continue
        manifest, manifest_error = _project_manifest_summary(project_root, project_name)
        raw_data = manifest.get("raw_data") or {}
        raw_path = raw_data.get("original_path")
        raw_path_exists = bool(raw_path and os.path.exists(os.path.expanduser(str(raw_path))))
        counts = _quick_project_counts(project_dir)
        catalog.append({
            "project_name": project_name,
            "display_name": status_doc.get("display_name") or project_name,
            "status": status,
            "created_at": manifest.get("created_at") or status_doc.get("created_at"),
            "updated_at": manifest.get("updated_at") or status_doc.get("updated_at") or _file_mtime(get_project_manifest_path(project_root, project_name)),
            "dataset_name": raw_data.get("dataset_name") or os.path.basename(str(raw_path or "")) or "n/a",
            "raw_path": raw_path,
            "raw_path_exists": raw_path_exists,
            "thumbnail_path": None,
            "counts": counts,
            "warning_count": 0 if raw_path_exists and manifest_error is None else 1,
            "registry": None,
            "project_manifest": manifest,
            "project_manifest_error": manifest_error,
            "loaded": False,
        })
    result = sorted(catalog, key=lambda item: str(item.get("display_name") or item.get("project_name")).lower())
    _log_timing("list_project_catalog_lightweight", start)
    return result


def rename_project_label(project_root: str, project_name: str, new_name: str) -> dict[str, Any]:
    clean_name = str(new_name or "").strip()
    if clean_name == "":
        raise ValueError("Project name is empty.")
    status = _load_project_status(project_root, project_name)
    status["display_name"] = clean_name
    return _save_project_status(project_root, project_name, status)


def _update_project_name_in_json(path: str, project_name: str) -> None:
    document = _read_json_if_present(path)
    if not isinstance(document, dict):
        return
    document["project_name"] = project_name
    document["updated_at"] = get_new_york_timestamp()
    _write_json(path, document)


def rename_project(project_root: str, project_name: str, new_project_name: str) -> dict[str, Any]:
    clean_name = sanitize_name(new_project_name, default="")
    if clean_name == "":
        raise ValueError("Project name is empty.")
    if clean_name == project_name:
        return {"project_name": project_name, "project_dir": get_project_dir(project_root, project_name), "renamed_from": project_name}
    source_dir = get_project_dir(project_root, project_name)
    target_dir = get_project_dir(project_root, clean_name)
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Project folder not found: {source_dir}")
    if os.path.exists(target_dir):
        raise FileExistsError(f"Project already exists: {clean_name}")
    shutil.move(source_dir, target_dir)
    _update_project_name_in_json(os.path.join(target_dir, "project.json"), clean_name)
    _update_project_name_in_json(os.path.join(target_dir, ASSET_REGISTRY_FILENAME), clean_name)
    status = _load_project_status(project_root, clean_name)
    status["project_name"] = clean_name
    status["display_name"] = clean_name
    status["renamed_from"] = project_name
    _save_project_status(project_root, clean_name, status)
    return {"project_name": clean_name, "project_dir": target_dir, "renamed_from": project_name}


def archive_project(project_root: str, project_name: str) -> dict[str, Any]:
    status = _load_project_status(project_root, project_name)
    status["status"] = "archived"
    status["archived_at"] = get_new_york_timestamp()
    return _save_project_status(project_root, project_name, status)


def restore_project(project_root: str, project_name: str) -> dict[str, Any]:
    status = _load_project_status(project_root, project_name)
    status["status"] = "active"
    status["restored_at"] = get_new_york_timestamp()
    return _save_project_status(project_root, project_name, status)


def duplicate_project(project_root: str, project_name: str, new_project_name: str | None = None) -> dict[str, Any]:
    source_dir = get_project_dir(project_root, project_name)
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Project folder not found: {source_dir}")
    base_name = sanitize_name(new_project_name or f"{project_name}_copy", default="project_copy")
    candidate = base_name
    suffix = 1
    while os.path.exists(get_project_dir(project_root, candidate)):
        candidate = f"{base_name}_{suffix}"
        suffix += 1
    target_dir = get_project_dir(project_root, candidate)
    shutil.copytree(source_dir, target_dir)
    status = _load_project_status(project_root, candidate)
    status["display_name"] = candidate
    status["duplicated_from"] = project_name
    status["created_at"] = get_new_york_timestamp()
    _save_project_status(project_root, candidate, status)
    return {"project_name": candidate, "project_dir": target_dir}


def delete_project_to_trash(project_root: str, project_name: str) -> dict[str, Any]:
    source_dir = get_project_dir(project_root, project_name)
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Project folder not found: {source_dir}")
    trash_root = os.path.join(project_root, ".trash")
    os.makedirs(trash_root, exist_ok=True)
    trash_name = sanitize_name(f"{get_new_york_timestamp()}_{project_name}", default="deleted_project")
    target_dir = os.path.join(trash_root, trash_name)
    shutil.move(source_dir, target_dir)
    return {"project_name": project_name, "trash_dir": target_dir}


def _asset_physical_paths(project_root: str, project_name: str, asset: dict[str, Any]) -> list[str]:
    project_dir = os.path.abspath(get_project_dir(project_root, project_name))
    files = asset.get("files") or {}
    paths = []

    def append_path(value: Any) -> None:
        if value in (None, "", []):
            return
        if isinstance(value, list):
            for item in value:
                append_path(item)
            return
        text = str(value)
        path = text if os.path.isabs(text) else os.path.join(project_dir, text)
        path = os.path.abspath(path)
        try:
            common = os.path.commonpath([project_dir, path])
        except ValueError:
            return
        if common != project_dir or path == project_dir:
            return
        if os.path.exists(path):
            paths.append(path)

    for value in files.values():
        append_path(value)

    unique = []
    for path in sorted(set(paths), key=lambda item: (len(item), item.lower())):
        if any(path == parent or path.startswith(parent + os.sep) for parent in unique):
            continue
        unique.append(path)
    return unique


def _unique_trash_dir(project_dir: str, kind: str, asset_id: str) -> str:
    trash_root = os.path.join(project_dir, ".trash")
    os.makedirs(trash_root, exist_ok=True)
    base_name = sanitize_name(f"{get_new_york_timestamp()}_{kind}_{asset_id}", default="deleted_asset")
    candidate = os.path.join(trash_root, base_name)
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(trash_root, f"{base_name}_{suffix}")
        suffix += 1
    return candidate


def delete_project_asset_to_trash(project_root: str, project_name: str, kind: str, asset_id: str) -> dict[str, Any]:
    if kind not in ASSET_KINDS:
        raise ValueError(f"Unsupported asset kind: {kind}")
    registry = load_project_assets(project_root, project_name)
    asset = _find_asset(registry, kind, asset_id)
    project_dir = os.path.abspath(get_project_dir(project_root, project_name))
    physical_paths = _asset_physical_paths(project_root, project_name, asset)
    trash_dir = _unique_trash_dir(project_dir, kind, asset_id)
    moved = []
    if physical_paths:
        os.makedirs(trash_dir, exist_ok=True)
    for source_path in physical_paths:
        relative_path = os.path.relpath(source_path, project_dir)
        target_path = os.path.join(trash_dir, relative_path)
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        shutil.move(source_path, target_path)
        moved.append(relative_path)
    now = get_new_york_timestamp()
    asset["status"] = "deleted"
    asset["deleted_at"] = now
    asset["updated_at"] = now
    asset["trash_dir"] = _relative(project_dir, trash_dir) if moved else None
    asset["deleted_files"] = moved
    warnings = list(asset.get("warnings") or [])
    if moved and "Physical files were moved to project trash." not in warnings:
        warnings.append("Physical files were moved to project trash.")
    if not moved and "No physical files were found to move." not in warnings:
        warnings.append("No physical files were found to move.")
    asset["warnings"] = warnings
    save_project_assets(project_root, project_name, registry)
    return load_project_assets(project_root, project_name)


def _find_asset_by_legacy(registry: dict[str, Any], kind: str, legacy_key: Any) -> str | None:
    if legacy_key is None or str(legacy_key).strip() == "":
        return None
    legacy_text = str(legacy_key).strip()
    assets = registry.get("assets", {}).get(kind) or {}
    expected = _asset_id(kind, legacy_text)
    if expected in assets:
        return expected
    for asset_id, asset in assets.items():
        if str(asset.get("legacy_key") or "").strip() == legacy_text:
            return asset_id
    return None


def _dependency(kind: str, asset_id: str | None, label: Any = None) -> dict[str, Any] | None:
    if not asset_id:
        return None
    return {
        "kind": SINGULAR_KIND[kind],
        "id": asset_id,
        "label": str(label or ""),
    }


def _append_dependency(asset: dict[str, Any], dependency: dict[str, Any] | None) -> None:
    if not dependency:
        return
    dependencies = list(asset.get("depends_on") or [])
    key = (dependency.get("kind"), dependency.get("id"))
    if key not in {(item.get("kind"), item.get("id")) for item in dependencies}:
        dependencies.append(dependency)
    asset["depends_on"] = dependencies


def _append_used_by(registry: dict[str, Any], dependency: dict[str, Any], dependent: dict[str, Any]) -> None:
    kind_plural = {
        "mask": "masks",
        "cluster": "clusters",
        "analysis_run": "analysis_runs",
        "export": "exports",
    }.get(dependency.get("kind"))
    asset = (registry.get("assets", {}).get(kind_plural or "") or {}).get(dependency.get("id"))
    if not asset:
        return
    used_by = list(asset.get("used_by") or [])
    key = (dependent.get("kind"), dependent.get("id"))
    if key not in {(item.get("kind"), item.get("id")) for item in used_by}:
        used_by.append(dependent)
    asset["used_by"] = used_by


def _reset_dependency_fields(registry: dict[str, Any]) -> None:
    for kind in ASSET_KINDS:
        for asset in (registry.get("assets", {}).get(kind) or {}).values():
            asset["depends_on"] = []
            asset["used_by"] = []
            asset["warnings"] = []


def resolve_asset_dependencies(project_root: str, project_name: str, registry: dict[str, Any] | None = None) -> dict[str, Any]:
    registry = _normalize_registry(registry, project_name) if registry is not None else load_project_assets(project_root, project_name, persist=False)
    _reset_dependency_fields(registry)
    _resolve_cluster_dependencies(registry)
    _resolve_analysis_dependencies(project_root, project_name, registry)
    _resolve_export_dependencies(registry)
    _annotate_dependency_warnings(registry)
    return registry


def _resolve_cluster_dependencies(registry: dict[str, Any]) -> None:
    for cluster_id, cluster in (registry.get("assets", {}).get("clusters") or {}).items():
        metadata = cluster.get("metadata") or {}
        if metadata.get("source_scope") == "mask":
            source_name = metadata.get("source_name")
            mask_id = _find_asset_by_legacy(registry, "masks", source_name)
            dependency = _dependency("masks", mask_id, source_name)
            _append_dependency(cluster, dependency)
            if dependency:
                _append_used_by(registry, dependency, {"kind": "cluster", "id": cluster_id, "label": cluster.get("name")})


def _resolve_analysis_dependencies(project_root: str, project_name: str, registry: dict[str, Any]) -> None:
    analyses_root = get_analysis_runs_root(project_root, project_name)
    for run_id, run in (registry.get("assets", {}).get("analysis_runs") or {}).items():
        legacy_key = run.get("legacy_key") or run_id
        metadata = dict(run.get("metadata") or {})
        run_dir = os.path.join(analyses_root, sanitize_name(legacy_key, default="analysis_run"))
        metadata_path = os.path.join(run_dir, "metadata.json")
        if os.path.exists(metadata_path):
            metadata_doc = _read_json_if_present(metadata_path) or {}
            metadata.update(metadata_doc)
        _append_run_mask_dependencies(registry, run, run_id, metadata)
        _append_run_cluster_dependencies(project_root, project_name, registry, run, run_id, run_dir, metadata)


def _append_run_mask_dependencies(registry: dict[str, Any], run: dict[str, Any], run_id: str, metadata: dict[str, Any]) -> None:
    candidates = []
    mask_name = metadata.get("mask_name")
    if mask_name and str(mask_name).strip().lower() != "whole_image":
        candidates.append(mask_name)
    active_context = metadata.get("active_mask_context") or {}
    candidates.extend(active_context.get("active_mask_names") or [])
    analysis_input = metadata.get("analysis_input") or {}
    if analysis_input.get("source_name"):
        candidates.append(analysis_input.get("source_name"))
    for candidate in candidates:
        mask_id = _find_asset_by_legacy(registry, "masks", candidate)
        dependency = _dependency("masks", mask_id, candidate)
        _append_dependency(run, dependency)
        if dependency:
            _append_used_by(registry, dependency, {"kind": "analysis_run", "id": run_id, "label": run.get("name")})


def _append_run_cluster_dependencies(
    project_root: str,
    project_name: str,
    registry: dict[str, Any],
    run: dict[str, Any],
    run_id: str,
    run_dir: str,
    metadata: dict[str, Any],
) -> None:
    cluster_candidates = []
    analysis_input = metadata.get("analysis_input") or {}
    if analysis_input.get("source_artifact_id"):
        cluster_candidates.append(analysis_input.get("source_artifact_id"))
    dependency_manifest_path = os.path.join(run_dir, "dependencies", "clusters", "cluster_region_dependency.json")
    dependency_manifest = _read_json_if_present(dependency_manifest_path) or {}
    if dependency_manifest.get("source_artifact_id"):
        cluster_candidates.append(dependency_manifest.get("source_artifact_id"))
    for candidate in cluster_candidates:
        cluster_id = _find_asset_by_legacy(registry, "clusters", candidate)
        dependency = _dependency("clusters", cluster_id, candidate)
        _append_dependency(run, dependency)
        if dependency:
            _append_used_by(registry, dependency, {"kind": "analysis_run", "id": run_id, "label": run.get("name")})
    if dependency_manifest.get("source_name"):
        mask_id = _find_asset_by_legacy(registry, "masks", dependency_manifest.get("source_name"))
        dependency = _dependency("masks", mask_id, dependency_manifest.get("source_name"))
        _append_dependency(run, dependency)
        if dependency:
            _append_used_by(registry, dependency, {"kind": "analysis_run", "id": run_id, "label": run.get("name")})


def _resolve_export_dependencies(registry: dict[str, Any]) -> None:
    for export_id, export in (registry.get("assets", {}).get("exports") or {}).items():
        run_legacy = (export.get("metadata") or {}).get("run_id")
        run_id = _find_asset_by_legacy(registry, "analysis_runs", run_legacy)
        dependency = _dependency("analysis_runs", run_id, run_legacy)
        _append_dependency(export, dependency)
        if dependency:
            _append_used_by(registry, dependency, {"kind": "export", "id": export_id, "label": export.get("name")})


def _annotate_dependency_warnings(registry: dict[str, Any]) -> None:
    for kind in ASSET_KINDS:
        for asset in (registry.get("assets", {}).get(kind) or {}).values():
            warnings = list(asset.get("warnings") or [])
            if asset.get("status") == "missing":
                warnings.append("Physical files are missing.")
            elif asset.get("status") == "deleted":
                warnings.append("Physical files were moved to project trash.")
            for dependency in asset.get("depends_on") or []:
                dep_asset = _get_asset(registry, dependency.get("kind"), dependency.get("id"))
                if not dep_asset:
                    warnings.append(f"Dependency missing: {dependency.get('label') or dependency.get('id')}")
                elif dep_asset.get("status") == "archived":
                    warnings.append(f"Dependency archived: {dep_asset.get('name') or dep_asset.get('legacy_key')}")
                elif dep_asset.get("status") == "missing":
                    warnings.append(f"Dependency missing: {dep_asset.get('name') or dep_asset.get('legacy_key')}")
                elif dep_asset.get("status") == "deleted":
                    warnings.append(f"Dependency deleted: {dep_asset.get('name') or dep_asset.get('legacy_key')}")
            if asset.get("kind") == "analysis_run":
                snapshot = (asset.get("metadata") or {}).get("snapshot") or {}
                if not (snapshot.get("figures") or snapshot.get("tables") or snapshot.get("reports")):
                    warnings.append("Saved outputs are incomplete.")
                if asset.get("depends_on") and not (snapshot.get("analysis_mask") or snapshot.get("region_masks") or snapshot.get("cluster_dependency")):
                    warnings.append("Dependency snapshots are incomplete; rerun/reproduction may require original assets.")
            asset["warnings"] = sorted(set(warnings))


def _get_asset(registry: dict[str, Any], kind: str | None, asset_id: str | None) -> dict[str, Any] | None:
    plural = {
        "mask": "masks",
        "cluster": "clusters",
        "analysis_run": "analysis_runs",
        "export": "exports",
    }.get(kind or "")
    if not plural or not asset_id:
        return None
    return (registry.get("assets", {}).get(plural) or {}).get(asset_id)


def save_project_assets(project_root: str, project_name: str, registry: dict[str, Any]) -> dict[str, Any]:
    project_dir = get_project_dir(project_root, project_name)
    os.makedirs(project_dir, exist_ok=True)
    persisted = {
        key: value
        for key, value in dict(registry or {}).items()
        if key not in {"project_manifest", "project_manifest_error"}
    }
    normalized = _normalize_registry(persisted, project_name)
    normalized["updated_at"] = get_new_york_timestamp()
    path = get_project_assets_path(project_root, project_name)
    temp_path = f"{path}.tmp"
    _remove_file_if_present(temp_path)
    with open(path, "w") as f:
        json.dump(json_ready(normalized), f, indent=2)
    return normalized


def load_project_assets(project_root: str, project_name: str, *, persist: bool = True) -> dict[str, Any]:
    start = time.perf_counter()
    if project_name is None or str(project_name).strip() == "":
        return _empty_registry(None)
    project_name = str(project_name).strip()
    path = get_project_assets_path(project_root, project_name)
    registry = _normalize_registry(_read_json_if_present(path), project_name)
    _scan_masks(project_root, project_name, registry)
    _scan_clusters(project_root, project_name, registry)
    _scan_analysis_runs(project_root, project_name, registry)
    registry = resolve_asset_dependencies(project_root, project_name, registry)
    try:
        registry["project_manifest"] = load_project_manifest(project_root, project_name)
    except Exception as exc:
        registry["project_manifest_error"] = str(exc)
    if persist:
        registry = save_project_assets(project_root, project_name, registry)
    _log_timing(f"load_project_assets:{project_name}:persist={persist}", start)
    return registry


def _find_asset(registry: dict[str, Any], kind: str, asset_id: str) -> dict[str, Any]:
    assets = registry.get("assets", {}).get(kind) or {}
    if asset_id not in assets:
        raise KeyError(f"Unknown {SINGULAR_KIND.get(kind, kind)} asset: {asset_id}")
    return assets[asset_id]


def rename_project_asset(project_root: str, project_name: str, kind: str, asset_id: str, new_name: str) -> dict[str, Any]:
    if kind not in ASSET_KINDS:
        raise ValueError(f"Unsupported asset kind: {kind}")
    clean_name = str(new_name or "").strip()
    if clean_name == "":
        raise ValueError("Asset name is empty.")
    registry = load_project_assets(project_root, project_name)
    asset = _find_asset(registry, kind, asset_id)
    asset["name"] = clean_name
    asset["updated_at"] = get_new_york_timestamp()
    save_project_assets(project_root, project_name, registry)
    return load_project_assets(project_root, project_name)


def archive_project_asset(project_root: str, project_name: str, kind: str, asset_id: str) -> dict[str, Any]:
    if kind not in ASSET_KINDS:
        raise ValueError(f"Unsupported asset kind: {kind}")
    registry = load_project_assets(project_root, project_name)
    asset = _find_asset(registry, kind, asset_id)
    if asset.get("status") == "missing":
        raise ValueError("Missing assets cannot be archived; restore the files or keep the missing marker.")
    asset["status"] = "archived"
    asset["updated_at"] = get_new_york_timestamp()
    save_project_assets(project_root, project_name, registry)
    return load_project_assets(project_root, project_name)


def restore_project_asset(project_root: str, project_name: str, kind: str, asset_id: str) -> dict[str, Any]:
    if kind not in ASSET_KINDS:
        raise ValueError(f"Unsupported asset kind: {kind}")
    registry = load_project_assets(project_root, project_name)
    asset = _find_asset(registry, kind, asset_id)
    asset["status"] = "active"
    asset["updated_at"] = get_new_york_timestamp()
    save_project_assets(project_root, project_name, registry)
    return load_project_assets(project_root, project_name)


def active_asset_options(registry: dict[str, Any], kind: str) -> list[tuple[str, str]]:
    options = []
    for asset in (registry.get("assets", {}).get(kind) or {}).values():
        if asset.get("status") != "active":
            continue
        label = asset.get("name") or asset.get("legacy_key") or asset.get("id")
        legacy_key = asset.get("legacy_key") or asset.get("id")
        if label != legacy_key:
            label = f"{label} ({legacy_key})"
        options.append((label, legacy_key))
    return sorted(options, key=lambda item: str(item[0]).lower())


__all__ = [
    "active_asset_options",
    "archive_project",
    "archive_project_asset",
    "delete_project_asset_to_trash",
    "delete_project_to_trash",
    "duplicate_project",
    "get_project_assets_path",
    "get_project_status_path",
    "list_project_catalog",
    "list_project_catalog_lightweight",
    "load_project_assets",
    "rename_project",
    "rename_project_label",
    "rename_project_asset",
    "resolve_asset_dependencies",
    "restore_project",
    "restore_project_asset",
    "save_project_assets",
]
