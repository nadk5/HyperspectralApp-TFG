"""Mask-stage controller callbacks."""

from __future__ import annotations

import os
import html as html_lib
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import app.mask_workflow as app_mask_workflow
from masks.editor import launch_pixel_mask_editor
from storage.mask_store import (
    DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX,
    discover_importable_masks,
    find_projects_with_same_raw_path,
    get_project_raw_data,
    horizontal_crop_pad_mask,
    import_aligned_mask_to_current_project,
    import_mask_to_current_project,
    list_masks_for_project,
    load_mask_array_from_project,
    load_raw_mask_array_from_project,
    load_existing_mask_dataset,
    save_mask_to_project,
)
from storage.project_paths import get_new_york_timestamp

from ._rgb_cache import get_or_build_false_rgb, get_workspace_false_rgb

MASK_PREVIEW_GREEN = (0.05, 0.58, 0.22, 1.0)
MASK_PREVIEW_CMAP = ListedColormap([
    (0.0, 0.0, 0.0, 0.0),
    MASK_PREVIEW_GREEN,
])
MASK_PREVIEW_ALONE_CMAP = ListedColormap([
    (1.0, 1.0, 1.0, 1.0),
    MASK_PREVIEW_GREEN,
])


class MaskController:
    """Own project-backed mask load/save/clear flows."""

    def __init__(
        self,
        *,
        state,
        project_root: str,
        load_mask_button,
        save_mask_button,
        button_loading: Callable[[Any, str], AbstractContextManager],
        project_dd,
        mask_dd,
        import_project_dd,
        import_mask_dd,
        import_mask_name_text,
        refresh_import_projects_button,
        preview_import_mask_button,
        import_mask_button,
        active_masks_select,
        activate_masks_button,
        main_view_out,
        mask_editor_controls_out,
        new_project_name_text,
        mask_name_text,
        mask_selection_mode_toggle,
        mask_mode_toggle,
        set_status: Callable[[str], None],
        disconnect_active_selector: Callable[[], None],
        clear_cluster_state: Callable[..., None],
        clear_base_mask: Callable[[], None],
        clear_active_masks_selection: Callable[[], None],
        set_base_mask: Callable[..., Any],
        clear_prepare_cache: Callable[..., None],
        clear_analysis_cache: Callable[[], None],
        restore_project_despike_state: Callable[[str], dict[str, Any] | None],
        update_spectra_selector: Callable[[], None],
        update_summary: Callable[[], None],
        refresh_visible_ui: Callable[[], None],
        refresh_projects: Callable[[], None],
        refresh_masks: Callable[[], None],
        refresh_cluster_artifacts: Callable[[], None],
        refresh_active_mask_widgets: Callable[[], None],
        display_tool_figures: Callable[[str, list[Any], str | None, Any | None], None],
        sync_saved_artifact_selection: Callable[..., None],
        sync_project_dropdowns: Callable[[str | None], None],
        select_project_mask: Callable[[str | None], None],
        set_active_masks_from_names: Callable[[list[str]], dict[str, Any]],
        has_cluster_state: Callable[[], bool],
        close_workspace_figure: Callable[[], None],
        render_workspace_image: Callable[..., None],
        set_workspace_header: Callable[[str, str, str], None],
        redraw_current_view: Callable[[str], None],
        set_workflow_mode: Callable[..., None],
        sync_analysis_target_mode: Callable[[], str],
        compute_buffered_mask: Callable[[], None],
        get_pending_project_action: Callable[[], dict[str, Any] | None],
        clear_pending_project_action: Callable[[], None],
        bootstrap_project: Callable[[str, str | None], Any],
        save_prepared_selection_as_mask_action: Callable[..., None],
        save_clustering_snapshot_action: Callable[..., None],
        get_base_mask: Callable[[], Any],
        normalize_mask_for_current_image: Callable[..., Any],
        import_group_toggle=None,
        import_mask_details_html=None,
        external_import_confirm_check=None,
        align_import_mask_button=None,
        align_left_button=None,
        align_right_button=None,
        align_reset_button=None,
        align_confirm_button=None,
        align_cancel_button=None,
        alignment_status_html=None,
    ) -> None:
        self.state = state
        self.project_root = project_root
        self.load_mask_button = load_mask_button
        self.save_mask_button = save_mask_button
        self.button_loading = button_loading
        self.project_dd = project_dd
        self.mask_dd = mask_dd
        self.import_project_dd = import_project_dd
        self.import_mask_dd = import_mask_dd
        self.import_mask_name_text = import_mask_name_text
        self.import_group_toggle = import_group_toggle
        self.import_mask_details_html = import_mask_details_html
        self.external_import_confirm_check = external_import_confirm_check
        self._import_mask_summaries = []
        self.align_import_mask_button = align_import_mask_button
        self.align_left_button = align_left_button
        self.align_right_button = align_right_button
        self.align_reset_button = align_reset_button
        self.align_confirm_button = align_confirm_button
        self.align_cancel_button = align_cancel_button
        self.alignment_status_html = alignment_status_html
        self._alignment_state = None
        self.refresh_import_projects_button = refresh_import_projects_button
        self.preview_import_mask_button = preview_import_mask_button
        self.import_mask_button = import_mask_button
        self.active_masks_select = active_masks_select
        self.activate_masks_button = activate_masks_button
        self.main_view_out = main_view_out
        self.mask_editor_controls_out = mask_editor_controls_out
        self.new_project_name_text = new_project_name_text
        self.mask_name_text = mask_name_text
        self.mask_selection_mode_toggle = mask_selection_mode_toggle
        self.mask_mode_toggle = mask_mode_toggle
        self.set_status = set_status
        self.disconnect_active_selector = disconnect_active_selector
        self.clear_cluster_state = clear_cluster_state
        self.clear_base_mask = clear_base_mask
        self.clear_active_masks_selection = clear_active_masks_selection
        self.set_base_mask = set_base_mask
        self.clear_prepare_cache = clear_prepare_cache
        self.clear_analysis_cache = clear_analysis_cache
        self.restore_project_despike_state = restore_project_despike_state
        self.update_spectra_selector = update_spectra_selector
        self.update_summary = update_summary
        self.refresh_visible_ui = refresh_visible_ui
        self.refresh_projects = refresh_projects
        self.refresh_masks = refresh_masks
        self.refresh_cluster_artifacts = refresh_cluster_artifacts
        self.refresh_active_mask_widgets = refresh_active_mask_widgets
        self.display_tool_figures = display_tool_figures
        self.sync_saved_artifact_selection = sync_saved_artifact_selection
        self.sync_project_dropdowns = sync_project_dropdowns
        self.select_project_mask = select_project_mask
        self.set_active_masks_from_names = set_active_masks_from_names
        self.has_cluster_state = has_cluster_state
        self.close_workspace_figure = close_workspace_figure
        self.render_workspace_image = render_workspace_image
        self.set_workspace_header = set_workspace_header
        self.redraw_current_view = redraw_current_view
        self.set_workflow_mode = set_workflow_mode
        self.sync_analysis_target_mode = sync_analysis_target_mode
        self.compute_buffered_mask = compute_buffered_mask
        self.get_pending_project_action = get_pending_project_action
        self.clear_pending_project_action = clear_pending_project_action
        self.bootstrap_project = bootstrap_project
        self.save_prepared_selection_as_mask_action = save_prepared_selection_as_mask_action
        self.save_clustering_snapshot_action = save_clustering_snapshot_action
        self.get_base_mask = get_base_mask
        self.normalize_mask_for_current_image = normalize_mask_for_current_image

    def apply_mask_mode(self, change=None) -> None:
        if change is not None and change.get("name") != "value":
            return
        app_mask_workflow.apply_mask_mode_state(self.state)
        self.clear_analysis_cache()
        self.compute_buffered_mask()
        self.update_summary()
        self.refresh_visible_ui()
        self.redraw_current_view()

    def apply_mask_selection_mode(self, change) -> None:
        if change is not None and change.get("name") != "value":
            return
        new_mode = change["new"] if change is not None else self.mask_selection_mode_toggle.value
        self.disconnect_active_selector()
        self.clear_prepare_cache(retain_corrected_cube=True)
        outcome = app_mask_workflow.apply_mask_selection_mode_state(
            self.state,
            new_mode,
            has_cluster_state=self.has_cluster_state(),
        )
        if not outcome["accepted"]:
            self.mask_selection_mode_toggle.value = outcome["mode"]
            self.set_status(outcome["status"])
            return
        self.update_summary()
        self.refresh_visible_ui()
        self.redraw_current_view("Current dataset view")
        self.set_status(outcome["status"])

    def set_pending_mask_preview(self, mask, *, source_type, source_label, metadata=None):
        return app_mask_workflow.set_pending_mask_preview(
            self.state,
            mask,
            source_type=source_type,
            source_label=source_label,
            normalize_mask=lambda value, label: self.normalize_mask_for_current_image(value, label=label),
            timestamp_provider=get_new_york_timestamp,
            metadata=metadata,
        )

    def clear_pending_mask_preview(self) -> None:
        app_mask_workflow.clear_pending_mask_preview(self.state)

    def _ensure_project_for_mask_preview(self):
        project_name = app_mask_workflow.ensure_project_for_mask_preview(
            self.state,
            project_root=self.project_root,
            requested_project_name=self.new_project_name_text.value,
            bootstrap_project=lambda name: self.bootstrap_project(name, origin_tool="mask"),
        )
        self.refresh_projects()
        self.sync_project_dropdowns(project_name)
        return project_name

    def save_mask_preview(self, *, apply_mode):
        mask_name = self.mask_name_text.value.strip()
        project_name = self._ensure_project_for_mask_preview()
        result = app_mask_workflow.save_mask_preview(
            self.state,
            project_root=self.project_root,
            project_name=project_name,
            mask_name=mask_name,
            apply_mode=apply_mode,
        )
        saved_mask_name = result.get("mask_name", mask_name)
        self.mask_name_text.value = saved_mask_name
        self.refresh_masks()
        self.refresh_cluster_artifacts()
        self.sync_saved_artifact_selection(project_name=project_name, mask_name=saved_mask_name)
        return result

    def _refresh_after_active_mask_change(self, *, title):
        self.mask_selection_mode_toggle.value = "manual"
        self.sync_analysis_target_mode()
        self.clear_prepare_cache(retain_corrected_cube=True)
        self.compute_buffered_mask()
        self.refresh_active_mask_widgets()
        self.update_summary()
        self.refresh_visible_ui()
        self.redraw_current_view(title)

    def _apply_saved_mask_names(self, mask_names, *, title="Current dataset view"):
        self.clear_cluster_state(reset_mode=False)
        self.set_active_masks_from_names(mask_names)
        self._refresh_after_active_mask_change(title=title)

    def activate_selected_masks(self, _=None) -> None:
        with self.button_loading(self.activate_masks_button, "Activating masks...") as active:
            if not active:
                return
            selected = list(self.active_masks_select.value or [])
            if not selected and self.mask_dd.value:
                selected = [self.mask_dd.value]
            try:
                self.clear_cluster_state(reset_mode=False)
                context = self.set_active_masks_from_names(selected)
                self._refresh_after_active_mask_change(title="Active joint mask")
                overlap_pixels = int((context.get("overlap") or {}).get("overlap_pixel_count", 0) or 0)
                warning = (
                    f" Overlap warning: {overlap_pixels} pixels are labeled as __overlap__ for provenance."
                    if overlap_pixels > 0 else ""
                )
                self.set_status(
                    f"Activated {int(context.get('active_mask_count', 0))} saved mask(s) as a temporary joint analysis domain "
                    f"({int(context.get('joint_pixel_count', 0))} pixels).{warning}"
                )
            except Exception as e:
                self.set_status(f"Activate masks failed: {type(e).__name__}: {e}")

    def clear_active_masks(self, _=None) -> None:
        self.clear_active_masks_selection()
        self.clear_cluster_state(reset_mode=False)
        self.clear_prepare_cache(retain_corrected_cube=True)
        self.refresh_active_mask_widgets()
        self.update_summary()
        self.refresh_visible_ui()
        self.redraw_current_view("Current dataset view")
        self.set_status("Active mask selection cleared. Whole-image processing is active until another mask is selected.")

    def save_pending_mask_preview(self, _=None) -> None:
        try:
            result = self.save_mask_preview(apply_mode="save")
            saved_mask_name = result.get("mask_name", self.mask_name_text.value.strip())
            self.clear_pending_mask_preview()
            self.update_summary()
            self.refresh_visible_ui()
            self.set_status(f"Saved mask as '{saved_mask_name}'.")
        except Exception as e:
            self.set_status(f"Save mask preview failed: {type(e).__name__}: {e}")

    def save_pending_mask_preview_apply(self, _=None) -> None:
        try:
            result = self.save_mask_preview(apply_mode="apply_current")
            saved_mask_name = result.get("mask_name", self.mask_name_text.value.strip())
            self.clear_pending_mask_preview()
            self._apply_saved_mask_names([saved_mask_name])
            self.set_status(f"Saved mask as '{saved_mask_name}' and set it as the current active mask.")
        except Exception as e:
            self.set_status(f"Save and apply mask preview failed: {type(e).__name__}: {e}")

    def save_pending_mask_preview_add(self, _=None) -> None:
        try:
            result = self.save_mask_preview(apply_mode="add_to_active_group")
            saved_mask_name = result.get("mask_name", self.mask_name_text.value.strip())
            active_names = app_mask_workflow.active_mask_names_after_add(self.state, saved_mask_name)
            self.clear_pending_mask_preview()
            self._apply_saved_mask_names(active_names, title="Active joint mask")
            self.set_status(f"Saved mask as '{saved_mask_name}' and added it to the active mask group.")
        except Exception as e:
            self.set_status(f"Save and add mask preview failed: {type(e).__name__}: {e}")

    def apply_selected_mask(self, full_mask, label, *, source_type="manual_draw", drawing_tool=None, extra_metadata=None):
        try:
            selected_mask = self.set_pending_mask_preview(
                full_mask,
                source_type=source_type,
                source_label=label,
                metadata={
                    "drawing_tool": drawing_tool or label,
                    "raw_image_path": self.state.get("raw_file_path"),
                    "project": self.state.get("current_project"),
                    **dict(extra_metadata or {}),
                },
            )
        except Exception as e:
            self.set_status(f"Apply mask failed: {e}")
            return False
        self.state["active_selector"] = None
        self.update_summary()
        self.refresh_visible_ui()
        self.render_workspace_image(self.state["false_rgb"], mask=selected_mask, title="Pending mask preview")
        self.set_status(
            f"{label} captured as a pending mask preview ({int(selected_mask.sum())} pixels). "
            "Save this mask before applying it to the active workflow."
        )
        return True

    def launch_mask_creation_editor(self, default_tool=None, title="Create a mask/base region, then apply it"):
        if self.state["cube_data"] is None or self.state["false_rgb"] is None:
            self.set_status("Load an image first.")
            return
        self.disconnect_active_selector()
        self.close_workspace_figure()

        def close_mask_editor(*, applied=False):
            self.state["active_selector"] = None
            if applied:
                return
            self.refresh_visible_ui()
            self.redraw_current_view("Mask workspace")

        def apply_created_mask(created_mask):
            return self.apply_selected_mask(created_mask, "Drawn mask", drawing_tool=default_tool)

        workspace_preview, preview_step = get_workspace_false_rgb(self.state, self.state["false_rgb"])
        rows, cols = self.state["cube_data"].shape[1:]
        self.state["active_selector"] = launch_pixel_mask_editor(
            false_rgb=self.state["false_rgb"],
            initial_mask=np.zeros((rows, cols), dtype=bool),
            output_widget=self.main_view_out,
            controls_output_widget=self.mask_editor_controls_out,
            apply_callback=apply_created_mask,
            close_callback=close_mask_editor,
            title=title,
            default_mode="add",
            default_tool=default_tool,
            display_image=workspace_preview,
            display_step=preview_step,
        )
        self.refresh_visible_ui()
        self.set_workspace_header(title, "Interactive mask editor is active in the central workspace.", "mask editor")

    def create_mask(self, _=None) -> None:
        self.launch_mask_creation_editor(
            default_tool=None,
            title="Create a mask",
        )

    def edit_mask(self, _=None) -> None:
        if self.state["cube_data"] is None or self.state["false_rgb"] is None:
            self.set_status("Load an image first.")
            return
        if self.state.get("base_mask") is None:
            self.set_status("No mask loaded yet.")
            return
        self.disconnect_active_selector()
        self.close_workspace_figure()

        def close_mask_editor(*, applied=False):
            self.state["active_selector"] = None
            if applied:
                return
            self.refresh_visible_ui()
            self.redraw_current_view("Mask workspace")

        def apply_edited_mask(edited_mask):
            try:
                edited_mask = self.set_pending_mask_preview(
                    edited_mask,
                    source_type="manual_edit",
                    source_label="Edited mask",
                    metadata={
                        "drawing_tool": "edit",
                        "derived_from_mask_name": self.state.get("current_mask_name"),
                        "raw_image_path": self.state.get("raw_file_path"),
                        "project": self.state.get("current_project"),
                    },
                )
            except Exception as e:
                self.set_status(f"Apply edited mask failed: {e}")
                return False
            self.state["active_selector"] = None
            self.update_summary()
            self.refresh_visible_ui()
            self.render_workspace_image(self.state["false_rgb"], mask=edited_mask, title="Pending edited mask preview")
            self.set_status(
                f"Edited mask captured as a pending preview ({int(edited_mask.sum())} pixels). "
                "Save this mask before applying it to the active workflow."
            )
            return True

        workspace_preview, preview_step = get_workspace_false_rgb(self.state, self.state["false_rgb"])
        self.state["active_selector"] = launch_pixel_mask_editor(
            false_rgb=self.state["false_rgb"],
            initial_mask=self.state["base_mask"],
            output_widget=self.main_view_out,
            controls_output_widget=self.mask_editor_controls_out,
            apply_callback=apply_edited_mask,
            close_callback=close_mask_editor,
            title="Click or drag to edit mask",
            display_image=workspace_preview,
            display_step=preview_step,
        )
        self.refresh_visible_ui()
        self.set_workspace_header("Edit active mask", "Interactive mask editor is active in the central workspace.", "mask editor")

    def _current_import_group(self):
        value = getattr(self.import_group_toggle, "value", None)
        return value if value in {"same_image", "other_projects"} else "same_image"

    def _selected_import_summary(self):
        source_project = self.import_project_dd.value
        source_mask_name = self.import_mask_dd.value
        for item in self._import_mask_summaries:
            if item.get("project_name") == source_project and item.get("mask_name") == source_mask_name:
                return item
        return None

    def _summaries_for_current_group(self):
        group = self._current_import_group()
        return [item for item in self._import_mask_summaries if item.get("group") == group]

    @staticmethod
    def _shape_label(shape):
        if not shape:
            return "n/a"
        try:
            return " x ".join(str(int(v)) for v in shape)
        except Exception:
            return str(shape)

    @staticmethod
    def _escape(value):
        return html_lib.escape(str(value))

    def _import_project_options_for_group(self):
        grouped = {}
        for item in self._summaries_for_current_group():
            project_name = item.get("project_name")
            if not project_name:
                continue
            grouped.setdefault(project_name, []).append(item)
        options = []
        for project_name in sorted(grouped):
            items = grouped[project_name]
            dataset_names = sorted({str(item.get("source_image_name") or "n/a") for item in items})
            dataset_label = dataset_names[0] if len(dataset_names) == 1 else f"{len(dataset_names)} datasets"
            options.append((f"{project_name} - {dataset_label} ({len(items)} masks)", project_name))
        return options

    def _format_import_mask_option(self, item):
        mask_name = item.get("mask_name") or ""
        shape = self._shape_label(item.get("shape"))
        status = item.get("compatibility_status") or "unknown"
        date = item.get("modified_at") or "date n/a"
        if status == "same_image":
            prefix = "Compatible"
        elif status == "external_same_shape":
            prefix = "External"
        elif status in {"external_horizontal_small_mismatch", "same_image_horizontal_small_mismatch"}:
            prefix = "Align required"
        else:
            prefix = "Blocked"
        return f"{prefix}: {mask_name} | {shape} | {date}"

    def _set_import_detail(self, html_text):
        if self.import_mask_details_html is not None:
            self.import_mask_details_html.value = html_text

    def _set_alignment_controls_visible(self, visible):
        display = "" if visible else "none"
        for widget in (
            self.align_left_button,
            self.align_right_button,
            self.align_reset_button,
            self.align_confirm_button,
            self.align_cancel_button,
            self.alignment_status_html,
        ):
            if widget is not None:
                widget.layout.display = display

    def _set_align_button_visible(self, visible):
        if self.align_import_mask_button is not None:
            self.align_import_mask_button.layout.display = "" if visible else "none"
        if self.import_mask_button is not None:
            self.import_mask_button.layout.display = "none" if visible else ""

    def update_import_mask_details(self):
        summary = self._selected_import_summary()
        self._set_align_button_visible(False)
        if self.external_import_confirm_check is not None:
            self.external_import_confirm_check.value = False
            self.external_import_confirm_check.layout.display = "none"
        if summary is None:
            self._set_import_detail("<i>Select an import source to see compatibility details.</i>")
            return
        status = summary.get("compatibility_status") or "unknown"
        import_allowed = bool(summary.get("import_allowed"))
        alignment_allowed = bool(summary.get("alignment_allowed"))
        external = bool(summary.get("imported_from_external_project"))
        self._set_align_button_visible(alignment_allowed)
        if self.external_import_confirm_check is not None and summary.get("requires_external_confirmation"):
            self.external_import_confirm_check.layout.display = ""
        border = "#c9dfcf" if status == "same_image" else "#e8d6a8" if import_allowed else "#e0b7b7"
        background = "#eaf5ee" if status == "same_image" else "#fff6e6" if import_allowed else "#fff0f0"
        if alignment_allowed:
            title = "Small width mismatch - horizontal alignment required"
        else:
            title = "Same image / compatible mask" if status == "same_image" else "External mask" if external else "Compatibility warning"
        warnings = list(summary.get("warnings") or [])
        if import_allowed and external and not warnings:
            warnings.append("Spatial alignment is not guaranteed; this imports a pixel mask only.")
        warning_html = "".join(f"<li>{self._escape(warning)}</li>" for warning in warnings)
        if not warning_html:
            warning_html = "<li>No compatibility warnings.</li>"
        mask_shape_label = self._shape_label(summary.get("shape"))
        current_shape_label = self._shape_label(summary.get("current_image_shape"))
        dimension_comparison_html = ""
        if not import_allowed:
            dimension_comparison_html = (
                "<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:8px 0;"
                "font-size:12px;'>"
                "<div style='padding:8px;border:1px solid #e0b7b7;border-radius:6px;background:#fffafa;'>"
                "<b>Loaded project image</b><br>"
                f"{self._escape(current_shape_label)}</div>"
                "<div style='padding:8px;border:1px solid #e0b7b7;border-radius:6px;background:#fffafa;'>"
                "<b>Mask being imported</b><br>"
                f"{self._escape(mask_shape_label)}</div>"
                "</div>"
            )
        self._set_import_detail(
            "<div style='padding:10px;border-radius:8px;"
            f"background:{background};border:1px solid {border};line-height:1.45;'>"
            f"<b>{self._escape(title)}</b><br>"
            f"<b>Source project:</b> {self._escape(summary.get('source_project_name') or summary.get('project_name') or 'n/a')}<br>"
            f"<b>Source dataset:</b> {self._escape(summary.get('source_image_name') or 'n/a')}<br>"
            f"<b>Mask:</b> {self._escape(summary.get('mask_name') or 'n/a')}<br>"
            f"<b>Date:</b> {self._escape(summary.get('modified_at') or 'n/a')}<br>"
            f"<b>Mask shape:</b> {self._escape(mask_shape_label)}<br>"
            f"<b>Current image shape:</b> {self._escape(current_shape_label)}<br>"
            f"<b>Status:</b> {self._escape(status)}"
            f"<ul style='margin:6px 0 0 18px;padding:0;'>{warning_html}</ul>"
            f"{dimension_comparison_html}"
            "</div>"
        )

    def refresh_import_projects(self, _=None) -> None:
        project_name = self.state.get("current_project")
        if not project_name:
            self.import_project_dd.options = []
            self.import_mask_dd.options = []
            self.import_mask_name_text.value = ""
            self._import_mask_summaries = []
            self.update_import_mask_details()
            self.set_status("Open or save a project before importing masks from another project.")
            return
        try:
            current_shape = None
            if self.state.get("cube_data") is not None:
                current_shape = tuple(np.asarray(self.state["cube_data"]).shape[1:3])
            discovery = discover_importable_masks(
                self.project_root,
                project_name,
                current_image_shape=current_shape,
                current_raw_path=self.state.get("raw_file_path"),
                horizontal_tolerance=DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX,
            )
            self._import_mask_summaries = list(discovery.get("all") or [])
            options = self._import_project_options_for_group()
            self.import_project_dd.options = options
            if options:
                self.import_project_dd.value = options[0][1]
                self.refresh_import_masks()
                same_count = len(discovery.get("same_image") or [])
                external_count = len(discovery.get("other_projects") or [])
                self.set_status(
                    f"Found {same_count} same-image mask(s) and {external_count} external project mask(s) for import."
                )
            else:
                self.import_mask_dd.options = []
                self.import_mask_name_text.value = ""
                self.update_import_mask_details()
                group_label = "same-image compatible" if self._current_import_group() == "same_image" else "external project"
                self.set_status(f"No {group_label} masks were found. Try the other import group or refresh sources.")
        except Exception as e:
            self.import_project_dd.options = []
            self.import_mask_dd.options = []
            self.import_mask_name_text.value = ""
            self._import_mask_summaries = []
            self.update_import_mask_details()
            self.set_status(f"Could not scan compatible projects: {type(e).__name__}: {e}")

    def refresh_import_masks(self, _=None) -> None:
        source_project = self.import_project_dd.value
        if not source_project:
            self.import_mask_dd.options = []
            self.import_mask_name_text.value = ""
            self.update_import_mask_details()
            return
        try:
            masks = [
                item for item in self._summaries_for_current_group()
                if item.get("project_name") == source_project
            ]
            options = [(self._format_import_mask_option(item), item["mask_name"]) for item in masks]
            self.import_mask_dd.options = options
            if options:
                self.import_mask_dd.value = options[0][1]
                self.prefill_import_mask_name()
            else:
                self.import_mask_name_text.value = ""
                self.update_import_mask_details()
        except Exception as e:
            self.import_mask_dd.options = []
            self.import_mask_name_text.value = ""
            self.update_import_mask_details()
            self.set_status(f"Could not list source masks: {type(e).__name__}: {e}")

    def prefill_import_mask_name(self, _=None) -> None:
        mask_name = self.import_mask_dd.value
        if mask_name:
            self.import_mask_name_text.value = str(mask_name)
        self.update_import_mask_details()

    def _build_import_mask_preview_figure(self, source_project, source_mask_name, mask):
        mask = np.asarray(mask).astype(bool)
        mask_shape = tuple(mask.shape)
        false_rgb = self.state.get("false_rgb")
        image_shape = tuple(np.asarray(false_rgb).shape[:2]) if false_rgb is not None else None
        cube_data = self.state.get("cube_data")
        if image_shape is None and cube_data is not None:
            image_shape = tuple(np.asarray(cube_data).shape[1:3])
        shape_matches = image_shape is not None and mask_shape == tuple(image_shape)

        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8.6, 6.2))
        overlayed = shape_matches and false_rgb is not None
        if overlayed:
            ax.imshow(false_rgb, interpolation="nearest")
            ax.imshow(np.where(mask, 1.0, np.nan), cmap=MASK_PREVIEW_CMAP, alpha=0.55, interpolation="nearest")
            ax.contour(mask.astype(float), levels=[0.5], colors=["#064f1f"], linewidths=0.7)
            title = f"Preview: {source_mask_name} from {source_project}"
            subtitle = f"Overlay on current image | shape {mask_shape} | pixels {int(mask.sum()):,}"
        else:
            ax.imshow(mask.astype(float), cmap=MASK_PREVIEW_ALONE_CMAP, interpolation="nearest", vmin=0, vmax=1)
            if mask.any():
                ax.contour(mask.astype(float), levels=[0.5], colors=["#064f1f"], linewidths=0.7)
            title = f"Preview: {source_mask_name} from {source_project}"
            if image_shape is None:
                subtitle = f"Mask only - no current image is loaded | shape {mask_shape} | pixels {int(mask.sum()):,}"
            elif shape_matches:
                subtitle = (
                    "Mask only - current false RGB preview is not available "
                    f"| shape {mask_shape} | pixels {int(mask.sum()):,}"
                )
            else:
                subtitle = (
                    "Mask only - shape mismatch with current image "
                    f"{tuple(image_shape)} | mask shape {mask_shape} | pixels {int(mask.sum()):,}"
                )
        ax.set_title(f"{title}\n{subtitle}", fontsize=11)
        ax.axis("off")
        fig.tight_layout()
        return fig, shape_matches, overlayed

    def preview_selected_import_mask(self, _=None) -> None:
        with self.button_loading(self.preview_import_mask_button, "Previewing...") as active:
            if not active:
                return
            source_project = self.import_project_dd.value
            source_mask_name = self.import_mask_dd.value
            summary = self._selected_import_summary()
            if summary is not None:
                source_project = summary.get("project_name")
                source_mask_name = summary.get("mask_name")
            if not source_project:
                self.set_status("Choose a source project before previewing a mask.")
                return
            if not source_mask_name:
                self.set_status("Choose a source mask before previewing.")
                return
            try:
                mask = load_mask_array_from_project(self.project_root, source_project, source_mask_name)
                figure, shape_matches, overlayed = self._build_import_mask_preview_figure(source_project, source_mask_name, mask)
                signature = (
                    "mask_import_preview",
                    source_project,
                    source_mask_name,
                    tuple(mask.shape),
                    int(mask.sum()),
                )
                self.display_tool_figures("Mask import preview", [figure], owner="mask", signature=signature)
                if summary is not None and summary.get("imported_from_external_project") and shape_matches:
                    self.set_status(
                        f"Previewing external mask '{source_mask_name}' from project '{source_project}'. "
                        "Dimensions match, but spatial alignment is not guaranteed. No mask was imported or applied."
                    )
                elif overlayed:
                    self.set_status(
                        f"Previewing mask '{source_mask_name}' from project '{source_project}'. "
                        "No mask was imported or applied."
                    )
                elif shape_matches:
                    self.set_status(
                        f"Previewing mask '{source_mask_name}' from project '{source_project}' as mask-only because "
                        "the current false RGB preview is not available. No mask was imported or applied."
                    )
                else:
                    self.set_status(
                        f"Previewing mask '{source_mask_name}' from project '{source_project}' as mask-only because its shape "
                        "does not match the current image. No mask was imported or applied."
                    )
            except Exception as e:
                self.set_status(f"Preview mask failed: {type(e).__name__}: {e}")

    def _alignment_status_text(self):
        if not self._alignment_state:
            return "<i>No mask alignment is active.</i>"
        summary = self._alignment_state.get("summary") or {}
        return (
            "<div style='padding:8px;border:1px solid #e8d6a8;border-radius:6px;background:#fff6e6;line-height:1.45;'>"
            "<b>Horizontal alignment active</b><br>"
            f"Source project: {self._escape(summary.get('project_name') or 'n/a')}<br>"
            f"Mask: {self._escape(summary.get('mask_name') or 'n/a')}<br>"
            f"Source shape: {self._escape(self._shape_label(summary.get('shape')))} | "
            f"Target shape: {self._escape(self._shape_label(summary.get('current_image_shape')))}<br>"
            f"x_offset: <b>{int(self._alignment_state.get('x_offset', 0))}</b>"
            "</div>"
        )

    def _update_alignment_status(self):
        if self.alignment_status_html is not None:
            self.alignment_status_html.value = self._alignment_status_text()

    def _build_aligned_import_preview_figure(self):
        if not self._alignment_state:
            raise ValueError("No alignment workflow is active.")
        source_mask = self._alignment_state["source_mask"]
        target_shape = tuple(self._alignment_state["target_shape"])
        x_offset = int(self._alignment_state.get("x_offset", 0))
        aligned_mask = horizontal_crop_pad_mask(source_mask, target_shape, x_offset=x_offset)
        false_rgb = self.state.get("false_rgb")
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8.6, 6.2))
        if false_rgb is not None and tuple(np.asarray(false_rgb).shape[:2]) == tuple(target_shape):
            ax.imshow(false_rgb, interpolation="nearest")
            overlay = np.where(np.asarray(aligned_mask) != 0, 1.0, np.nan)
            ax.imshow(overlay, cmap=MASK_PREVIEW_CMAP, alpha=0.55, interpolation="nearest")
            if np.any(np.asarray(aligned_mask) != 0):
                ax.contour((np.asarray(aligned_mask) != 0).astype(float), levels=[0.5], colors=["#064f1f"], linewidths=0.7)
            subtitle = f"Overlay on current image | x_offset {x_offset} | output shape {tuple(aligned_mask.shape)}"
        else:
            ax.imshow((np.asarray(aligned_mask) != 0).astype(float), cmap=MASK_PREVIEW_ALONE_CMAP, interpolation="nearest", vmin=0, vmax=1)
            subtitle = f"Mask-only alignment preview | x_offset {x_offset} | output shape {tuple(aligned_mask.shape)}"
        summary = self._alignment_state.get("summary") or {}
        ax.set_title(
            f"Align import: {summary.get('mask_name')} from {summary.get('project_name')}\n{subtitle}",
            fontsize=11,
        )
        ax.axis("off")
        fig.tight_layout()
        return fig, aligned_mask

    def _render_alignment_preview(self):
        figure, aligned_mask = self._build_aligned_import_preview_figure()
        summary = (self._alignment_state or {}).get("summary") or {}
        signature = (
            "mask_import_alignment",
            summary.get("project_name"),
            summary.get("mask_name"),
            int((self._alignment_state or {}).get("x_offset", 0)),
            tuple(aligned_mask.shape),
            int(np.count_nonzero(aligned_mask)),
        )
        self.display_tool_figures("Mask import alignment", [figure], owner="mask", signature=signature)
        self._update_alignment_status()

    def start_alignment_import(self, _=None) -> None:
        with self.button_loading(self.align_import_mask_button, "Opening alignment...") as active:
            if not active:
                return
            summary = self._selected_import_summary()
            if summary is None or not summary.get("alignment_allowed"):
                self.set_status("Choose a small-width-mismatch mask before opening alignment.")
                return
            if self.state.get("cube_data") is None:
                self.set_status("Load the current project dataset before aligning an imported mask.")
                return
            try:
                source_project = summary.get("project_name")
                source_mask_name = summary.get("mask_name")
                source_mask = load_raw_mask_array_from_project(self.project_root, source_project, source_mask_name)
                target_shape = tuple(np.asarray(self.state["cube_data"]).shape[1:3])
                self._alignment_state = {
                    "summary": dict(summary),
                    "source_mask": source_mask,
                    "target_shape": target_shape,
                    "x_offset": 0,
                }
                self._set_alignment_controls_visible(True)
                self._render_alignment_preview()
                self.set_status(
                    f"Alignment opened for mask '{source_mask_name}'. Initial placement uses bottom-left anchoring; x_offset is 0."
                )
            except Exception as e:
                self._alignment_state = None
                self._set_alignment_controls_visible(False)
                self.set_status(f"Open alignment failed: {type(e).__name__}: {e}")

    def shift_alignment(self, delta):
        if not self._alignment_state:
            self.set_status("Open an alignment workflow before shifting the mask.")
            return
        self._alignment_state["x_offset"] = int(self._alignment_state.get("x_offset", 0)) + int(delta)
        try:
            self._render_alignment_preview()
            self.set_status(f"Updated horizontal mask alignment to x_offset {int(self._alignment_state['x_offset'])}.")
        except Exception as e:
            self.set_status(f"Update alignment failed: {type(e).__name__}: {e}")

    def move_alignment_left(self, _=None) -> None:
        self.shift_alignment(-1)

    def move_alignment_right(self, _=None) -> None:
        self.shift_alignment(1)

    def reset_alignment(self, _=None) -> None:
        if not self._alignment_state:
            self.set_status("Open an alignment workflow before resetting.")
            return
        self._alignment_state["x_offset"] = 0
        try:
            self._render_alignment_preview()
            self.set_status("Alignment reset to bottom-left initial placement (x_offset 0).")
        except Exception as e:
            self.set_status(f"Reset alignment failed: {type(e).__name__}: {e}")

    def cancel_alignment_import(self, _=None) -> None:
        self._alignment_state = None
        self._set_alignment_controls_visible(False)
        self._update_alignment_status()
        self.set_status("Mask alignment import cancelled. No mask was imported.")

    def confirm_alignment_import(self, _=None) -> None:
        with self.button_loading(self.align_confirm_button, "Importing aligned mask...") as active:
            if not active:
                return
            if not self._alignment_state:
                self.set_status("Open an alignment workflow before confirming import.")
                return
            current_project = self.state.get("current_project")
            new_mask_name = self.import_mask_name_text.value.strip()
            if not current_project:
                self.set_status("Open or save a project before importing masks.")
                return
            if not new_mask_name:
                self.set_status("Enter the new mask name to use in the current project.")
                return
            summary = self._alignment_state.get("summary") or {}
            try:
                target_shape = tuple(np.asarray(self.state["cube_data"]).shape[1:3])
                warnings = list(summary.get("warnings") or [])
                warning_text = " ".join(warnings) if warnings else None
                result = import_aligned_mask_to_current_project(
                    project_root=self.project_root,
                    current_project=current_project,
                    source_project=summary.get("project_name"),
                    source_mask_name=summary.get("mask_name"),
                    new_mask_name=new_mask_name,
                    current_image_shape=target_shape,
                    x_offset=int(self._alignment_state.get("x_offset", 0)),
                    current_raw_path=self.state.get("raw_file_path"),
                    horizontal_tolerance=DEFAULT_HORIZONTAL_IMPORT_TOLERANCE_PX,
                    warning_acknowledged=True,
                    import_warning=warning_text,
                )
                saved_mask_name = result.get("mask_name", new_mask_name)
                self.import_mask_name_text.value = saved_mask_name
                self._alignment_state = None
                self._set_alignment_controls_visible(False)
                self.refresh_masks()
                self.refresh_cluster_artifacts()
                self.sync_saved_artifact_selection(project_name=current_project, mask_name=saved_mask_name)
                self.update_summary()
                self.refresh_visible_ui()
                self.set_status(
                    f"Aligned mask imported as '{saved_mask_name}' with manual horizontal crop/pad."
                )
            except Exception as e:
                self.set_status(f"Confirm aligned import failed: {type(e).__name__}: {e}")

    def import_selected_mask(self, _=None) -> None:
        with self.button_loading(self.import_mask_button, "Importing mask...") as active:
            if not active:
                return
            current_project = self.state.get("current_project")
            source_project = self.import_project_dd.value
            source_mask_name = self.import_mask_dd.value
            summary = self._selected_import_summary()
            if summary is not None:
                source_project = summary.get("project_name")
                source_mask_name = summary.get("mask_name")
            new_mask_name = self.import_mask_name_text.value.strip()
            if not current_project:
                self.set_status("Open or save a project before importing masks.")
                return
            if self.state.get("cube_data") is None:
                self.set_status("Load the current project dataset before importing masks so shape compatibility can be checked.")
                return
            if not source_project or not source_mask_name:
                self.set_status("Choose a compatible source project and source mask first.")
                return
            if new_mask_name == "":
                self.set_status("Enter the new mask name to use in the current project.")
                return
            if summary is not None and not summary.get("import_allowed"):
                mask_shape_label = self._shape_label(summary.get("shape"))
                current_shape_label = self._shape_label(summary.get("current_image_shape"))
                if summary.get("alignment_allowed"):
                    self.set_status(
                        "This mask has a small width mismatch. Use Align and import to manually set horizontal alignment. "
                        f"Loaded image: {current_shape_label}; mask: {mask_shape_label}."
                    )
                    return
                self.set_status(
                    "Import blocked: selected mask dimensions do not match the current image. "
                    f"Loaded image: {current_shape_label}; mask: {mask_shape_label}. "
                    "No resizing or warping was performed."
                )
                return
            external = bool(summary.get("imported_from_external_project")) if summary is not None else False
            if external:
                if self.external_import_confirm_check is None or not self.external_import_confirm_check.value:
                    self.set_status(
                        "External mask import requires confirmation because spatial alignment cannot be guaranteed."
                    )
                    return
            try:
                current_shape = tuple(np.asarray(self.state["cube_data"]).shape[1:3])
                warnings = list((summary or {}).get("warnings") or [])
                warning_text = " ".join(warnings) if warnings else None
                result = import_mask_to_current_project(
                    project_root=self.project_root,
                    current_project=current_project,
                    source_project=source_project,
                    source_mask_name=source_mask_name,
                    new_mask_name=new_mask_name,
                    current_image_shape=current_shape,
                    current_raw_path=self.state.get("raw_file_path"),
                    allow_external_project=external,
                    external_import_confirmed=external,
                    import_warning=warning_text,
                )
                saved_mask_name = result.get("mask_name", new_mask_name)
                self.import_mask_name_text.value = saved_mask_name
                self.refresh_masks()
                self.refresh_cluster_artifacts()
                self.sync_saved_artifact_selection(project_name=current_project, mask_name=saved_mask_name)
                self.update_summary()
                self.refresh_visible_ui()
                if external:
                    self.set_status(
                        f"External mask imported as '{saved_mask_name}' from project '{source_project}'. "
                        "It is now a normal project mask, but spatial alignment was not guaranteed."
                    )
                else:
                    self.set_status(f"Mask imported as '{saved_mask_name}' from project '{source_project}'.")
            except Exception as e:
                self.set_status(f"Import mask failed: {type(e).__name__}: {e}")

    def load_project_mask_dataset(self, _=None) -> None:
        with self.button_loading(self.load_mask_button, "Loading mask...") as active:
            if not active:
                return
            self.disconnect_active_selector()
            project_name = self.state["current_project"] or self.project_dd.value
            mask_name = self.mask_dd.value
            if not project_name or not mask_name:
                self.set_status("Open a project and choose a mask first.")
                return
            try:
                cube_data, waves, full_mask = load_existing_mask_dataset(
                    self.project_root, project_name, mask_name
                )
                raw_data = get_project_raw_data(self.project_root, project_name)
                self.state["raw_file_path"] = raw_data.get("original_path")
                self.state["current_project"] = project_name
                self.state["cube_data"] = cube_data
                self.state["waves"] = waves
                self.state["false_rgb"] = get_or_build_false_rgb(self.state, cube_data, waves)
                loaded_mask = self.set_base_mask(full_mask, source="loaded", name=mask_name, dirty=False)
                self.clear_cluster_state(reset_mode=False)
                self.state["mask_selection_mode"] = "manual"
                self.state["analysis_mask"] = loaded_mask.copy()
                self.state["full_mask"] = loaded_mask.copy()
                self.mask_selection_mode_toggle.value = "manual"
                self.sync_analysis_target_mode()
                self.state["spectra_mode"] = "raw"
                self.set_workflow_mode("new")
                self.clear_prepare_cache()
                restored_despike = self.restore_project_despike_state(project_name)
                self.sync_project_dropdowns(project_name)
                self.select_project_mask(mask_name)
                self.update_spectra_selector()
                self.refresh_cluster_artifacts()
                self.update_summary()
                self.refresh_visible_ui()
                self.close_workspace_figure()
                self.redraw_current_view(f"Project mask: {mask_name}")
                status_message = (
                    f"Loaded mask '{mask_name}' from project '{project_name}'. Saved cluster artifacts are available for manual loading."
                )
                if restored_despike and restored_despike.get("loaded"):
                    status_message += (
                        f" Reconstructed the corrected cube from {int(restored_despike.get('correction_count', 0))} saved correction records and made it active."
                    )
                elif restored_despike and restored_despike.get("warning"):
                    status_message += f" {restored_despike['warning']}"
                self.set_status(status_message)
            except Exception as e:
                if "Original raw dataset path not found" in str(e):
                    self.set_status("Original raw dataset path not found. Please relink or restore the raw folder.")
                    return
                self.set_status(f"Load project mask failed: {type(e).__name__}: {e}")

    def clear_roi_and_mask(self, _=None) -> None:
        self.disconnect_active_selector()
        self.clear_cluster_state(reset_mode=False)
        self.clear_base_mask()
        self.clear_prepare_cache(retain_corrected_cube=True)
        self.update_spectra_selector()
        self.update_summary()
        self.refresh_visible_ui()
        self.redraw_current_view()
        if self.state.get("base_mask") is None:
            self.set_status("Stored mask cleared. Whole-image processing remains active, and any corrected cube stays selectable.")
        else:
            self.set_status("Mask cleared.")

    def save_mask(self, _=None) -> None:
        with self.button_loading(self.save_mask_button, "Saving mask...") as active:
            if not active:
                return
            if self.state["cube_data"] is None:
                self.set_status("Load an image first.")
                return
            if self.state.get("base_mask") is None:
                self.set_status("Create or load a mask first.")
                return
            if self.state.get("current_project"):
                project_name = self.state["current_project"]
            else:
                project_name = self.new_project_name_text.value.strip()
                if project_name == "":
                    self.set_status("Provide a project name to save this unsaved session.")
                    return
                project_dir = os.path.join(self.project_root, project_name)
                if os.path.isdir(project_dir):
                    self.set_status(
                        "This unsaved session must be saved as a new project. "
                        "That project name already exists; choose a different new name."
                    )
                    return
            mask_name = self.mask_name_text.value.strip()
            if mask_name == "":
                self.set_status("Please provide a mask name.")
                return
            overwrite = bool(
                self.state.get("current_project")
                and self.state.get("current_mask_name")
                and mask_name == self.state.get("current_mask_name")
            )
            try:
                pending_action = self.get_pending_project_action()
                if self.state.get("current_project") is None:
                    self.bootstrap_project(project_name, origin_tool="mask")
                if overwrite:
                    confirm_key = ("mask", project_name, mask_name)
                    if self.state.get("pending_overwrite_confirmation") != confirm_key:
                        self.state["pending_overwrite_confirmation"] = confirm_key
                        self.set_status(f"Will update mask: {mask_name}. Click Update Current Mask again to confirm.")
                        return
                result = save_mask_to_project(
                    project_root=self.project_root,
                    project_name=project_name,
                    cube_data=self.state["cube_data"],
                    waves=self.state["waves"],
                    full_mask=self.get_base_mask(),
                    raw_file_path=self.state["raw_file_path"],
                    mask_name=mask_name,
                    overwrite=overwrite,
                )
                saved_mask_name = result.get("mask_name", mask_name)
                self.state["current_project"] = project_name
                self.state["current_mask_name"] = saved_mask_name
                self.state["mask_dirty"] = False
                self.state["pending_overwrite_confirmation"] = None
                self.mask_name_text.value = saved_mask_name
                analysis_context = self.state.get("current_analysis_context")
                if isinstance(analysis_context, dict):
                    analysis_input = dict(analysis_context.get("analysis_input") or {})
                    source_artifact_id = analysis_input.get("source_artifact_id")
                    if (
                        (analysis_context.get("analysis_target_mode") or self.state.get("analysis_target_mode")) != "whole_image"
                        and analysis_context.get("area_mode") != "selected_clusters"
                        and analysis_context.get("prepared_input") != "selected_clusters"
                        and not source_artifact_id
                    ):
                        analysis_context["mask_name"] = saved_mask_name
                        analysis_context["mask_mode"] = "mask"
                        analysis_context["analysis_target_mode"] = "mask"
                self.clear_pending_project_action()
                self.refresh_projects()
                self.refresh_masks()
                self.refresh_cluster_artifacts()
                self.sync_saved_artifact_selection(project_name=project_name, mask_name=saved_mask_name)
                self.update_summary()
                self.refresh_visible_ui()
                if pending_action and pending_action.get("kind") in {
                    "save_prepared_selection_as_mask",
                    "save_prepared_selection_as_mask_apply_current",
                    "save_prepared_selection_as_mask_replace_subset",
                }:
                    self.set_status("Project saved. Continuing with 'Save selection as mask'...")
                    self.save_prepared_selection_as_mask_action()
                    return
                if pending_action and pending_action.get("kind") == "save_clustering_snapshot":
                    self.set_status("Project and mask saved. Continuing with 'Save cluster artifact'...")
                    self.save_clustering_snapshot_action()
                    return
                if overwrite:
                    self.set_status(f"Updated mask '{saved_mask_name}'. Folder: {result['project_dir']}")
                elif saved_mask_name != mask_name:
                    self.set_status(f"Mask saved as '{saved_mask_name}'. Folder: {result['project_dir']}")
                else:
                    self.set_status(f"Mask saved. Folder: {result['project_dir']}")
            except Exception as e:
                self.set_status(f"Save failed: {type(e).__name__}: {e}")
