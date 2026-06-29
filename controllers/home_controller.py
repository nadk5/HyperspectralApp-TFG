"""Home project explorer and dependency inspector."""

from __future__ import annotations

import html as html_lib
import inspect
import os
import time
from collections.abc import Callable
from typing import Any

import ipywidgets as widgets
from IPython.display import clear_output, display

from storage.project_assets import (
    archive_project,
    archive_project_asset,
    delete_project_asset_to_trash,
    delete_project_to_trash,
    duplicate_project,
    list_project_catalog_lightweight,
    load_project_assets,
    rename_project,
    rename_project_asset,
    restore_project,
    restore_project_asset,
)


def _timing_enabled() -> bool:
    return str(os.environ.get("HYPERSPECTRAL_TIMING", "")).strip().lower() in {"1", "true", "yes", "on"}


def _log_timing(label: str, start: float) -> None:
    if _timing_enabled():
        print(f"[timing] {label}: {time.perf_counter() - start:.3f}s")


KIND_TITLES = {
    "masks": "Masks",
    "clusters": "Cluster artifacts",
    "analysis_runs": "Analysis runs",
    "exports": "Reports / exports",
}

KIND_ICONS = {
    "project": "folder",
    "masks": "crop",
    "clusters": "sitemap",
    "analysis_runs": "bar-chart",
    "exports": "file-pdf-o",
    "metadata": "info-circle",
}


class HomeController:
    """Render and handle the catalog-style Home project explorer."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        main_view_output,
        project_dropdown=None,
        set_workspace_header: Callable[..., None],
        set_status: Callable[[str], None],
        refresh_after_change: Callable[[], None],
        open_mask: Callable[..., None],
        open_cluster: Callable[..., None],
        open_analysis_run: Callable[..., None],
        open_project: Callable[[str], None] | None = None,
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.main_view_output = main_view_output
        self.project_dropdown = project_dropdown
        self.set_workspace_header = set_workspace_header
        self.set_status = set_status
        self.refresh_after_change = refresh_after_change
        self.open_project = open_project
        self.open_mask = open_mask
        self.open_cluster = open_cluster
        self.open_analysis_run = open_analysis_run

        self.search_text = widgets.Text(
            placeholder="Search projects",
            layout=widgets.Layout(width="100%"),
            continuous_update=False,
        )
        self.refresh_projects_btn = widgets.Button(
            description="Refresh projects",
            icon="refresh",
            layout=widgets.Layout(width="150px"),
        )
        self.show_archived = widgets.Checkbox(value=False, description="Show archived/deleted", indent=False)
        self.selected_project = None
        self.selected_node = {"type": "project", "project_name": None}
        self.rename_text = widgets.Text(placeholder="New name", layout=widgets.Layout(width="100%"))
        self.delete_confirm_text = widgets.Text(placeholder="Type project name to confirm", layout=widgets.Layout(width="100%"))
        self._registry_cache: dict[str, dict[str, Any]] = {}

        self.search_text.observe(lambda change: self.render_home() if change["name"] == "value" else None, names="value")
        self.show_archived.observe(lambda change: self.render_home() if change["name"] == "value" else None, names="value")
        self.refresh_projects_btn.on_click(self._manual_refresh_projects)

    @staticmethod
    def _escape(value: Any) -> str:
        return html_lib.escape(str(value if value is not None else ""))

    def render_home(self) -> None:
        start = time.perf_counter()
        self.set_workspace_header(
            "Project Explorer",
            "Browse projects, inspect dependencies, and manage saved project assets.",
            "home",
        )
        with self.main_view_output:
            clear_output(wait=True)
            try:
                catalog = list_project_catalog_lightweight(self.project_root, include_archived=True)
            except Exception as exc:
                display(widgets.HTML(
                    "<div style='padding:18px;border:1px solid #d9b3b3;background:#fff1f1;'>"
                    "<b>Project explorer unavailable</b><br>"
                    f"{self._escape(type(exc).__name__)}: {self._escape(exc)}"
                    "</div>"
                ))
                return
            self._ensure_selection(catalog)
            display(self._explorer(catalog))
        _log_timing("home.render_home", start)

    def _invalidate_project_cache(self, project_name: str | None = None) -> None:
        if project_name is None:
            self._registry_cache.clear()
        else:
            self._registry_cache.pop(project_name, None)

    def _load_project_registry(self, project_name: str | None) -> dict[str, Any]:
        if not project_name:
            return {}
        if project_name not in self._registry_cache:
            start = time.perf_counter()
            self._registry_cache[project_name] = load_project_assets(self.project_root, project_name)
            _log_timing(f"home.load_selected_project_assets:{project_name}", start)
        return self._registry_cache[project_name]

    @staticmethod
    def _registry_counts(registry: dict[str, Any]) -> dict[str, int]:
        assets = registry.get("assets") or {}
        return {
            "masks": sum(1 for item in (assets.get("masks") or {}).values() if item.get("status") == "active"),
            "clusters": sum(1 for item in (assets.get("clusters") or {}).values() if item.get("status") == "active"),
            "analysis_runs": sum(1 for item in (assets.get("analysis_runs") or {}).values() if item.get("status") == "active"),
            "exports": sum(1 for item in (assets.get("exports") or {}).values() if item.get("status") == "active"),
            "reports": sum(1 for item in (assets.get("exports") or {}).values() if item.get("status") == "active"),
        }

    def _ensure_selection(self, catalog: list[dict[str, Any]]) -> None:
        visible = self._filtered_catalog(catalog)
        names = {item["project_name"] for item in visible}
        preferred = self.selected_project or self.state.get("current_project")
        if preferred not in names:
            preferred = None
        self.selected_project = preferred
        if self.selected_node.get("project_name") != preferred:
            self.selected_node = {"type": "project", "project_name": preferred}

    def _filtered_catalog(self, catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
        query = str(self.search_text.value or "").strip().lower()
        filtered = []
        for item in catalog:
            if item.get("status") == "archived" and not self.show_archived.value:
                continue
            haystack = " ".join([
                str(item.get("project_name") or ""),
                str(item.get("display_name") or ""),
                str(item.get("dataset_name") or ""),
            ]).lower()
            if query and query not in haystack:
                continue
            filtered.append(item)
        return filtered

    def _selected_project_descriptor(self, catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
        for item in catalog:
            if item.get("project_name") == self.selected_project:
                return item
        return None

    def _explorer(self, catalog: list[dict[str, Any]]):
        filtered = self._filtered_catalog(catalog)
        selected = self._selected_project_descriptor(catalog)
        registry = self._load_project_registry((selected or {}).get("project_name")) if selected else {}
        if selected and registry:
            selected = dict(selected)
            selected["counts"] = self._registry_counts(registry)
            selected["registry"] = registry
        return widgets.VBox(
            [
                widgets.HBox(
                    [self.search_text, self.refresh_projects_btn, self.show_archived],
                    layout=widgets.Layout(gap="10px", align_items="center"),
                ),
                widgets.HBox(
                    [
                        self._project_list(filtered),
                        self._project_tree(selected, registry),
                        self._inspector(selected, registry),
                    ],
                    layout=widgets.Layout(gap="12px", align_items="stretch", width="100%"),
                ),
            ],
            layout=widgets.Layout(gap="10px", width="100%"),
        )

    def _project_list(self, catalog: list[dict[str, Any]]):
        rows = []
        for project in catalog:
            button = widgets.Button(
                description=str(project.get("display_name") or project.get("project_name")),
                icon="folder-open" if project.get("project_name") == self.selected_project else "folder",
                button_style="primary" if project.get("project_name") == self.selected_project else "",
                layout=widgets.Layout(width="100%"),
                tooltip=str(project.get("project_name")),
            )
            button.on_click(lambda _button, name=project.get("project_name"): self._select_project(name))
            rows.append(widgets.VBox([
                button,
                widgets.HTML(self._project_row_meta(project)),
            ], layout=widgets.Layout(gap="2px")))
        if not rows:
            rows.append(widgets.HTML("<div style='padding:10px;color:#60736e;'>No projects found.</div>"))
        return widgets.VBox(
            [
                widgets.HTML("<div style='font-size:15px;font-weight:900;color:#172f2a;'>Projects</div>"),
                widgets.VBox(rows, layout=widgets.Layout(gap="8px", overflow_y="auto", max_height="640px")),
            ],
            layout=widgets.Layout(width="260px", min_width="240px", gap="8px"),
        )

    def _project_row_meta(self, project: dict[str, Any]) -> str:
        counts = project.get("counts") or {}
        warning = ""
        if project.get("warning_count"):
            warning = f" <span style='color:#8a5a00;'>warnings: {int(project.get('warning_count') or 0)}</span>"
        status = self._status_label(project.get("status"))
        return (
            "<div style='font-size:11px;color:#60736e;line-height:1.35;padding-left:2px;'>"
            f"{self._escape(project.get('dataset_name') or 'n/a')}<br>"
            f"{counts.get('masks', 0)} masks | {counts.get('clusters', 0)} clusters | "
            f"{counts.get('analysis_runs', 0)} runs<br>"
            f"status: {self._escape(status)}{warning}"
            "</div>"
        )

    def _project_tree(self, project: dict[str, Any] | None, registry: dict[str, Any]):
        if not project:
            return widgets.VBox(
                [
                    widgets.HTML("<div style='font-size:15px;font-weight:900;color:#172f2a;'>Project tree</div>"),
                    widgets.HTML("<div style='padding:10px;color:#60736e;'>Select a project.</div>"),
                ],
                layout=widgets.Layout(width="360px", min_width="320px", gap="8px"),
            )
        children = [
            self._tree_button("project", project.get("display_name") or project.get("project_name"), {"type": "project", "project_name": project.get("project_name")}),
            self._tree_group("masks", registry),
            self._tree_group("clusters", registry),
            self._tree_group("analysis_runs", registry),
            self._tree_group("exports", registry),
            self._tree_button("metadata", "Metadata", {"type": "metadata", "project_name": project.get("project_name")}),
        ]
        return widgets.VBox(
            [
                widgets.HTML("<div style='font-size:15px;font-weight:900;color:#172f2a;'>Project tree</div>"),
                widgets.VBox(children, layout=widgets.Layout(gap="6px", overflow_y="auto", max_height="640px")),
            ],
            layout=widgets.Layout(width="380px", min_width="340px", gap="8px"),
        )

    def _tree_group(self, kind: str, registry: dict[str, Any]):
        assets = list((registry.get("assets", {}).get(kind) or {}).values())
        if not self.show_archived.value:
            assets = [asset for asset in assets if asset.get("status") not in {"archived", "deleted"}]
        assets.sort(key=lambda item: str(item.get("name") or item.get("legacy_key") or "").lower())
        rows = [widgets.HTML(f"<div style='font-weight:900;color:#34474f;'>{KIND_TITLES[kind]}</div>")]
        for asset in assets:
            rows.append(self._tree_button(kind, asset.get("name") or asset.get("legacy_key"), {
                "type": "asset",
                "kind": kind,
                "asset_id": asset.get("id"),
                "project_name": self.selected_project,
            }, indent=True, status=asset.get("status")))
        if not assets:
            rows.append(widgets.HTML("<div style='font-size:12px;color:#60736e;padding-left:18px;'>No items</div>"))
        return widgets.VBox(rows, layout=widgets.Layout(gap="3px"))

    def _tree_button(self, icon_key: str, label: Any, node: dict[str, Any], *, indent: bool = False, status: Any = None):
        selected = self._same_node(self.selected_node, node)
        prefix = "   " if indent else ""
        button = widgets.Button(
            description=f"{prefix}{label}",
            icon=KIND_ICONS.get(icon_key, "circle"),
            button_style="primary" if selected else "",
            layout=widgets.Layout(width="100%"),
            tooltip=str(label),
        )
        button.on_click(lambda _button, n=dict(node): self._select_node(n))
        badge = "" if status is None else self._status_badge(status)
        return widgets.HBox([button, widgets.HTML(badge, layout=widgets.Layout(width="82px"))], layout=widgets.Layout(gap="5px"))

    @staticmethod
    def _same_node(left: dict[str, Any] | None, right: dict[str, Any] | None) -> bool:
        return dict(left or {}) == dict(right or {})

    def _inspector(self, project: dict[str, Any] | None, registry: dict[str, Any]):
        if not project:
            return widgets.HTML(
                "<div style='padding:12px;border:1px solid #d6e2df;background:#fbfcfd;min-width:320px;'>"
                "<b>Inspector</b><br>Select a project or asset."
                "</div>"
            )
        node = self.selected_node or {"type": "project", "project_name": project.get("project_name")}
        if node.get("type") == "asset":
            asset = (registry.get("assets", {}).get(node.get("kind")) or {}).get(node.get("asset_id"))
            return self._asset_inspector(project, node.get("kind"), asset)
        if node.get("type") == "metadata":
            return self._metadata_inspector(project, registry)
        return self._project_inspector(project, registry)

    def _project_inspector(self, project: dict[str, Any], registry: dict[str, Any]):
        project_name = project.get("project_name")
        self.rename_text.value = str(project_name)
        self.delete_confirm_text.value = ""
        open_btn = widgets.Button(description="Open project", icon="folder-open", button_style="primary", layout=widgets.Layout(width="130px"))
        rename_btn = widgets.Button(description="Rename", icon="pencil", layout=widgets.Layout(width="105px"))
        archive_btn = widgets.Button(
            description="Restore" if project.get("status") == "archived" else "Archive",
            icon="undo" if project.get("status") == "archived" else "archive",
            layout=widgets.Layout(width="105px"),
        )
        duplicate_btn = widgets.Button(description="Duplicate", icon="copy", layout=widgets.Layout(width="115px"))
        delete_btn = widgets.Button(description="Delete", icon="trash", button_style="danger", layout=widgets.Layout(width="105px"))
        open_btn.on_click(lambda _button, name=project_name: self._open_project(name))
        rename_btn.on_click(lambda _button, name=project_name: self._rename_project(name, self.rename_text.value))
        archive_btn.on_click(lambda _button, name=project_name: self._archive_or_restore_project(name))
        duplicate_btn.on_click(lambda _button, name=project_name: self._duplicate_project(name))
        delete_btn.on_click(lambda _button, name=project_name: self._delete_project(name))
        return widgets.VBox(
            [
                widgets.HTML(self._project_detail_html(project, registry)),
                widgets.HTML("<b>Project folder name</b>"),
                self.rename_text,
                widgets.HBox([open_btn, rename_btn, archive_btn], layout=widgets.Layout(gap="6px")),
                widgets.HBox([duplicate_btn, delete_btn], layout=widgets.Layout(gap="6px")),
                widgets.HTML("<b>Delete confirmation</b><br><span style='font-size:12px;color:#60736e;'>Type the project folder name before deleting to trash.</span>"),
                self.delete_confirm_text,
            ],
            layout=widgets.Layout(width="360px", min_width="340px", gap="8px"),
        )

    def _project_detail_html(self, project: dict[str, Any], registry: dict[str, Any]) -> str:
        counts = project.get("counts") or {}
        manifest = registry.get("project_manifest") or {}
        raw_path = project.get("raw_path") or "n/a"
        raw_state = "available" if project.get("raw_path_exists") else "missing"
        return (
            "<div style='padding:12px;border:1px solid #b8c7cc;background:#fbfcfd;'>"
            f"<div style='font-size:16px;font-weight:900;color:#172f2a;'>{self._escape(project.get('display_name'))}</div>"
            f"<div style='font-size:12px;color:#60736e;'>Folder: {self._escape(project.get('project_name'))}<br>"
            f"Status: {self._escape(self._status_label(project.get('status')))}<br>"
            f"Dataset: {self._escape(project.get('dataset_name'))}<br>"
            f"Raw path: {self._escape(raw_path)} ({raw_state})<br>"
            f"Schema: {self._escape(manifest.get('schema_version', 'n/a'))}</div>"
            "<hr style='border:none;border-top:1px solid #d6e2df;'>"
            f"Masks: {counts.get('masks', 0)}<br>Clusters: {counts.get('clusters', 0)}<br>"
            f"Analysis runs: {counts.get('analysis_runs', 0)}<br>Reports/exports: {counts.get('exports', 0)}<br>"
            f"Warnings: {int(project.get('warning_count') or 0)}"
            "</div>"
        )

    def _asset_inspector(self, project: dict[str, Any], kind: str, asset: dict[str, Any] | None):
        if not asset:
            return widgets.HTML("<div style='padding:12px;border:1px solid #d9b3b3;background:#fff1f1;'>Selected asset no longer exists.</div>")
        project_name = project.get("project_name")
        self.rename_text.value = str(asset.get("name") or asset.get("legacy_key") or asset.get("id"))
        open_btn = widgets.Button(description=self._open_label(kind), icon="folder-open", button_style="primary", layout=widgets.Layout(width="125px"))
        rename_btn = widgets.Button(description="Rename", icon="pencil", layout=widgets.Layout(width="105px"))
        is_deleted = asset.get("status") == "deleted"
        archive_btn = widgets.Button(
            description="Restore" if asset.get("status") == "archived" else "Archive",
            icon="undo" if asset.get("status") == "archived" else "archive",
            disabled=is_deleted or asset.get("status") == "missing",
            layout=widgets.Layout(width="105px"),
        )
        delete_btn = widgets.Button(
            description="Deleted" if is_deleted else "Delete",
            icon="trash",
            disabled=is_deleted,
            tooltip="Move this asset's physical files into the project trash.",
            button_style="danger" if not is_deleted else "",
            layout=widgets.Layout(width="105px"),
        )
        open_btn.disabled = kind == "exports" or asset.get("status") in {"missing", "deleted"}
        open_btn.on_click(lambda _button, k=kind, legacy=asset.get("legacy_key"), name=project_name: self._open_asset(name, k, legacy))
        rename_btn.on_click(lambda _button, k=kind, aid=asset.get("id"), name=project_name: self._rename_asset(name, k, aid, self.rename_text.value))
        archive_btn.on_click(lambda _button, k=kind, aid=asset.get("id"), name=project_name: self._archive_or_restore_asset(name, k, aid))
        delete_btn.on_click(lambda _button, k=kind, aid=asset.get("id"), name=project_name: self._delete_asset(name, k, aid))
        return widgets.VBox(
            [
                widgets.HTML(self._asset_detail_html(asset)),
                widgets.HTML("<b>Display name</b>"),
                self.rename_text,
                widgets.HBox([open_btn, rename_btn, archive_btn, delete_btn], layout=widgets.Layout(gap="6px", flex_flow="row wrap")),
            ],
            layout=widgets.Layout(width="380px", min_width="340px", gap="8px"),
        )

    def _asset_detail_html(self, asset: dict[str, Any]) -> str:
        depends = self._relationship_list(asset.get("depends_on"))
        used_by = self._relationship_list(asset.get("used_by"))
        warnings = "".join(f"<li>{self._escape(item)}</li>" for item in (asset.get("warnings") or [])) or "<li>None</li>"
        files = self._files_html(asset.get("files") or {})
        snapshot = (asset.get("metadata") or {}).get("snapshot")
        snapshot_html = ""
        if snapshot:
            snapshot_html = "<div style='margin-top:8px;'><b>Saved snapshot</b><ul style='margin:4px 0 0 18px;padding:0;'>"
            snapshot_html += "".join(f"<li>{self._escape(key)}: {'yes' if value else 'no'}</li>" for key, value in snapshot.items())
            snapshot_html += "</ul></div>"
        return (
            "<div style='padding:12px;border:1px solid #b8c7cc;background:#fbfcfd;'>"
            f"<div style='font-size:16px;font-weight:900;color:#172f2a;'>{self._escape(asset.get('name'))}</div>"
            f"<div style='font-size:12px;color:#60736e;'>ID: {self._escape(asset.get('id'))}<br>"
            f"Storage key: {self._escape(asset.get('legacy_key'))}<br>"
            f"Status: {self._escape(self._status_label(asset.get('status')))}</div>"
            f"<div style='margin-top:8px;'><b>Used by</b>{used_by}</div>"
            f"<div style='margin-top:8px;'><b>Depends on</b>{depends}</div>"
            f"{snapshot_html}"
            f"<div style='margin-top:8px;'><b>Warnings</b><ul style='margin:4px 0 0 18px;padding:0;'>{warnings}</ul></div>"
            f"<div style='margin-top:8px;'><b>Files</b>{files}</div>"
            "</div>"
        )

    def _metadata_inspector(self, project: dict[str, Any], registry: dict[str, Any]):
        manifest = registry.get("project_manifest") or {}
        status_error = registry.get("project_manifest_error")
        rows = [
            ("Project folder", project.get("project_name")),
            ("Display name", project.get("display_name")),
            ("Project status", self._status_label(project.get("status"))),
            ("Dataset", project.get("dataset_name")),
            ("Raw path", project.get("raw_path")),
            ("Raw path status", "available" if project.get("raw_path_exists") else "missing"),
            ("Manifest schema", manifest.get("schema_version", "n/a")),
            ("Manifest error", status_error or "none"),
        ]
        body = "".join(f"<dt>{self._escape(k)}</dt><dd>{self._escape(v)}</dd>" for k, v in rows)
        return widgets.HTML(
            "<div style='padding:12px;border:1px solid #b8c7cc;background:#fbfcfd;min-width:340px;'>"
            "<div style='font-size:16px;font-weight:900;color:#172f2a;'>Metadata</div>"
            "<dl style='display:grid;grid-template-columns:120px 1fr;gap:5px 10px;font-size:12px;'>"
            f"{body}</dl></div>"
        )

    def _relationship_list(self, items: Any) -> str:
        rows = "".join(
            f"<li>{self._escape(item.get('kind'))}: {self._escape(item.get('label') or item.get('id'))}</li>"
            for item in list(items or [])
        )
        return f"<ul style='margin:4px 0 0 18px;padding:0;'>{rows or '<li>None</li>'}</ul>"

    def _files_html(self, files: dict[str, Any]) -> str:
        rows = []
        for key, value in files.items():
            if value in (None, "", []):
                continue
            if isinstance(value, list):
                value = ", ".join(str(item) for item in value)
            rows.append(f"<li>{self._escape(key)}: {self._escape(value)}</li>")
        return f"<ul style='margin:4px 0 0 18px;padding:0;'>{''.join(rows) or '<li>None</li>'}</ul>"

    def _select_project(self, project_name: str) -> None:
        self.selected_project = project_name
        self.selected_node = {"type": "project", "project_name": project_name}
        self.render_home()

    def _manual_refresh_projects(self, _button=None) -> None:
        self._invalidate_project_cache()
        self.refresh_after_change()
        self.render_home()

    def _select_node(self, node: dict[str, Any]) -> None:
        self.selected_node = dict(node)
        if node.get("project_name"):
            self.selected_project = node.get("project_name")
        self.render_home()

    def _open_project(self, project_name: str) -> None:
        if self.project_dropdown is not None:
            try:
                self.project_dropdown.value = project_name
            except Exception:
                pass
        if self.open_project is None:
            self.set_status("Project selected in Home. Use the data panel open control to load it.")
            return
        self.open_project(project_name)

    def _rename_project(self, project_name: str, new_name: str) -> None:
        try:
            result = rename_project(self.project_root, project_name, new_name)
            new_project_name = result["project_name"]
            if self.state.get("current_project") == project_name:
                self.state["current_project"] = new_project_name
            self.selected_project = new_project_name
            self.selected_node = {"type": "project", "project_name": new_project_name}
            self.set_status(f"Project renamed from '{project_name}' to '{new_project_name}'.")
            self._invalidate_project_cache()
            self.refresh_after_change()
            self.render_home()
        except Exception as exc:
            self.set_status(f"Project rename failed: {type(exc).__name__}: {exc}")

    def _archive_or_restore_project(self, project_name: str) -> None:
        try:
            status = self._project_status(project_name)
            if status == "archived":
                restore_project(self.project_root, project_name)
                self.set_status(f"Project '{project_name}' restored.")
            else:
                if self.state.get("current_project") == project_name:
                    self.set_status("This project is currently open. Open another project or clear the session before archiving it.")
                    return
                archive_project(self.project_root, project_name)
                self.set_status(f"Project '{project_name}' archived.")
            self._invalidate_project_cache(project_name)
            self.refresh_after_change()
            self.render_home()
        except Exception as exc:
            self.set_status(f"Project archive/restore failed: {type(exc).__name__}: {exc}")

    def _duplicate_project(self, project_name: str) -> None:
        try:
            result = duplicate_project(self.project_root, project_name)
            self.selected_project = result["project_name"]
            self.selected_node = {"type": "project", "project_name": result["project_name"]}
            self.set_status(f"Duplicated project '{project_name}' to '{result['project_name']}'.")
            self._invalidate_project_cache()
            self.refresh_after_change()
            self.render_home()
        except Exception as exc:
            self.set_status(f"Project duplicate failed: {type(exc).__name__}: {exc}")

    def _delete_project(self, project_name: str) -> None:
        if self.state.get("current_project") == project_name:
            self.set_status("This project is currently open. Open another project or clear the session before deleting it.")
            return
        if self.delete_confirm_text.value.strip() != project_name:
            self.set_status(f"Type '{project_name}' in the confirmation box, then click Delete again.")
            return
        try:
            result = delete_project_to_trash(self.project_root, project_name)
            self.selected_project = None
            self.selected_node = {"type": "project", "project_name": None}
            self.set_status(f"Moved project '{project_name}' to trash: {result['trash_dir']}")
            self._invalidate_project_cache()
            self.refresh_after_change()
            self.render_home()
        except Exception as exc:
            self.set_status(f"Project delete failed: {type(exc).__name__}: {exc}")

    def _rename_asset(self, project_name: str, kind: str, asset_id: str, new_name: str) -> None:
        try:
            rename_project_asset(self.project_root, project_name, kind, asset_id, new_name)
            self.set_status("Asset label updated.")
            self._invalidate_project_cache(project_name)
            self.refresh_after_change()
            self.render_home()
        except Exception as exc:
            self.set_status(f"Rename failed: {type(exc).__name__}: {exc}")

    def _archive_or_restore_asset(self, project_name: str, kind: str, asset_id: str) -> None:
        try:
            registry = load_project_assets(self.project_root, project_name)
            asset = (registry.get("assets", {}).get(kind) or {}).get(asset_id)
            if not asset:
                self.set_status("Asset no longer exists.")
                return
            if asset.get("status") == "archived":
                restore_project_asset(self.project_root, project_name, kind, asset_id)
                self.set_status("Asset restored.")
            else:
                if project_name == self.state.get("current_project"):
                    active_reason = self._active_block_reason(kind, asset)
                    if active_reason:
                        self.set_status(active_reason)
                        return
                confirm_key = f"{project_name}:{kind}:{asset_id}"
                used_by = asset.get("used_by") or []
                if used_by and self.state.get("home_confirm_archive") != confirm_key:
                    self.state["home_confirm_archive"] = confirm_key
                    self.set_status(
                        f"Archive requested for '{asset.get('name')}'. It is used by {len(used_by)} item(s); click Archive again to confirm."
                    )
                    return
                archive_project_asset(self.project_root, project_name, kind, asset_id)
                self.state["home_confirm_archive"] = None
                self.set_status("Asset archived. Physical files were left untouched.")
            self._invalidate_project_cache(project_name)
            self.refresh_after_change()
            self.render_home()
        except Exception as exc:
            self.set_status(f"Archive/restore failed: {type(exc).__name__}: {exc}")

    def _delete_asset(self, project_name: str, kind: str, asset_id: str) -> None:
        try:
            registry = load_project_assets(self.project_root, project_name)
            asset = (registry.get("assets", {}).get(kind) or {}).get(asset_id)
            if not asset:
                self.set_status("Asset no longer exists.")
                return
            if asset.get("status") == "deleted":
                self.set_status("This asset is already deleted.")
                return
            if project_name == self.state.get("current_project"):
                active_reason = self._active_block_reason(kind, asset)
                if active_reason:
                    self.set_status(active_reason.replace("archiving", "deleting"))
                    return
            confirm_key = f"{project_name}:{kind}:{asset_id}"
            used_by = asset.get("used_by") or []
            if used_by and self.state.get("home_confirm_delete") != confirm_key:
                self.state["home_confirm_delete"] = confirm_key
                self.set_status(
                    f"Delete requested for '{asset.get('name')}'. It is used by {len(used_by)} item(s); click Delete again to move files to trash."
                )
                return
            delete_project_asset_to_trash(self.project_root, project_name, kind, asset_id)
            self.state["home_confirm_delete"] = None
            self.set_status("Asset files moved to project trash. Dependent items now show a deleted dependency warning.")
            self._invalidate_project_cache(project_name)
            self.refresh_after_change()
            self.render_home()
        except Exception as exc:
            self.set_status(f"Delete failed: {type(exc).__name__}: {exc}")

    def _active_block_reason(self, kind: str, asset: dict[str, Any]) -> str | None:
        legacy_key = asset.get("legacy_key")
        if kind == "masks":
            active_names = set((self.state.get("active_masks") or {}).keys())
            if legacy_key == self.state.get("current_mask_name") or legacy_key in active_names:
                return "This mask is active in the current workflow. Switch or clear it before archiving."
        if kind == "clusters" and legacy_key == self.state.get("current_cluster_artifact_id"):
            return "This cluster artifact is active in the current workflow. Switch or clear it before archiving."
        run_id = (asset.get("metadata") or {}).get("run_id")
        if kind == "analysis_runs" and self.state.get("current_analysis_run_id") in {legacy_key, run_id}:
            return "This analysis run is active in the current workflow. Open or create a different result before archiving."
        return None

    def _open_asset(self, project_name: str, kind: str, legacy_key: str | None) -> None:
        if not legacy_key:
            self.set_status("This asset has no loadable storage key.")
            return
        try:
            if kind == "masks":
                self._call_open_callback(self.open_mask, project_name, str(legacy_key))
            elif kind == "clusters":
                self._call_open_callback(self.open_cluster, project_name, str(legacy_key))
            elif kind == "analysis_runs":
                self._call_open_callback(self.open_analysis_run, project_name, str(legacy_key))
            else:
                self.set_status("This asset type cannot be opened from Home yet.")
        except Exception as exc:
            self.set_status(f"Open asset failed: {type(exc).__name__}: {exc}")

    @staticmethod
    def _call_open_callback(callback: Callable[..., None], project_name: str, legacy_key: str) -> None:
        use_two_arguments = True
        try:
            signature = inspect.signature(callback)
            positional = [
                param
                for param in signature.parameters.values()
                if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
            ]
            accepts_varargs = any(param.kind == param.VAR_POSITIONAL for param in signature.parameters.values())
            use_two_arguments = accepts_varargs or len(positional) >= 2
        except ValueError:
            use_two_arguments = True
        if use_two_arguments:
            callback(project_name, legacy_key)
        else:
            callback(legacy_key)

    def _project_status(self, project_name: str) -> str:
        for item in list_project_catalog_lightweight(self.project_root, include_archived=True):
            if item.get("project_name") == project_name:
                return str(item.get("status") or "active")
        return "active"

    def _status_label(self, status: Any) -> str:
        status = str(status or "active")
        return "available" if status == "active" else status

    def _status_badge(self, status: Any) -> str:
        status = str(status or "active")
        label = self._status_label(status)
        colors = {
            "active": ("#edf7f0", "#2f6f4e"),
            "archived": ("#f1f3f4", "#60736e"),
            "missing": ("#fff1f1", "#9f2f2f"),
            "deleted": ("#f8eeee", "#8a2432"),
        }
        background, color = colors.get(status, ("#f6f9fb", "#34474f"))
        return (
            f"<span style='display:inline-block;padding:3px 7px;border:1px solid {color};"
            f"background:{background};color:{color};font-size:11px;font-weight:800;'>{self._escape(label)}</span>"
        )

    def _open_label(self, kind: str) -> str:
        return {
            "masks": "Activate",
            "clusters": "Activate",
            "analysis_runs": "Open",
        }.get(kind, "Open")


__all__ = ["HomeController"]
