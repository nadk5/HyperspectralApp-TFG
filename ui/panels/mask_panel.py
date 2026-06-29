"""Mask toolbox panel builders."""

import ipywidgets as widgets

from ._shared import html, named_action_prompt, toolbox_panel, vbox


def _status_badge(*, title, message, tone="neutral"):
    colors = {
        "neutral": ("#eef5f4", "#d6e2df", "#17332d"),
        "saved": ("#eaf5ee", "#c9dfcf", "#1f5a33"),
        "unsaved": ("#fff6e6", "#e8d6a8", "#7a4d00"),
        "empty": ("#f5f6f7", "#d8dce0", "#465a61"),
    }
    background, border, text = colors.get(tone, colors["neutral"])
    return html(
        "<div style='padding:10px;border-radius:8px;"
        f"background:{background};border:1px solid {border};color:{text};'>"
        f"<b>{title}</b><br>{message}</div>"
    )


def _metric_strip(*, masked_pixels, total_pixels):
    total = int(total_pixels or 0)
    masked = int(masked_pixels or 0)
    percent = (100.0 * masked / total) if total > 0 else 0.0
    return html(
        "<div style='display:flex;gap:8px;flex-wrap:wrap;'>"
        f"<div style='padding:8px 10px;border:1px solid #d6e2df;border-radius:8px;background:#fbfcfd;'><b>Masked pixels</b><br>{masked:,}</div>"
        f"<div style='padding:8px 10px;border:1px solid #d6e2df;border-radius:8px;background:#fbfcfd;'><b>Coverage</b><br>{percent:.1f}%</div>"
        f"<div style='padding:8px 10px;border:1px solid #d6e2df;border-radius:8px;background:#fbfcfd;'><b>Image size</b><br>{total:,}</div>"
        "</div>"
    )


def _action_row(*buttons):
    return widgets.Box(
        list(buttons),
        layout=widgets.Layout(
            display="flex",
            flex_flow="row wrap",
            gap="8px",
            width="100%",
        ),
    )


def _pending_preview_controls(
    *,
    pending_preview,
    new_project_name_text,
    mask_name_text,
    save_preview_mask_btn,
    save_preview_apply_btn,
    save_preview_add_btn,
):
    if pending_preview is None:
        return []
    for button in (save_preview_mask_btn, save_preview_apply_btn, save_preview_add_btn):
        if button is not None:
            button.layout.width = "auto"
            button.layout.min_width = "0"
    source_type = (pending_preview or {}).get("source_type") or "mask_preview"
    pixel_count = int((pending_preview or {}).get("pixel_count", 0) or 0)
    return [
        _status_badge(
            title="Pending mask preview",
            message=(
                f"Preview source: <b>{source_type}</b>. Pixels: <b>{pixel_count:,}</b>. "
                "Save it here, then apply it to the active workflow if needed."
            ),
            tone="unsaved",
        ),
        new_project_name_text,
        mask_name_text,
        _action_row(save_preview_mask_btn, save_preview_apply_btn, save_preview_add_btn),
    ]


def _saved_mask_controls(
    *,
    active_masks_select,
    activate_masks_btn,
    clear_active_masks_btn,
    active_masks_status_html,
):
    if not all(widget is not None for widget in (
        active_masks_select,
        activate_masks_btn,
        clear_active_masks_btn,
        active_masks_status_html,
    )):
        return []
    active_masks_select.rows = 4
    for button in (activate_masks_btn, clear_active_masks_btn):
        button.layout.width = "auto"
        button.layout.min_width = "0"
    return [
        html("<b>Saved project masks</b>"),
        active_masks_status_html,
        active_masks_select,
        _action_row(activate_masks_btn, clear_active_masks_btn),
    ]


def build_mask_tab(
    *,
    loaded,
    mask_help=None,
    has_mask,
    mask_needs_save,
    mask_editor_active=False,
    mask_save_status=None,
    active_area_label,
    active_pixel_count=0,
    total_pixel_count=0,
    edit_mask_btn,
    clear_roi_mask_btn,
    save_project_mode,
    save_project_dd,
    new_project_name_text,
    mask_name_text,
    save_mask_btn,
    create_mask_btn,
    create_rectangle_btn=None,
    create_polygon_btn=None,
    create_brush_btn=None,
    mask_editor_controls_out=None,
    project_mask_dd=None,
    load_project_mask_btn=None,
    import_group_toggle=None,
    import_project_dd=None,
    import_mask_dd=None,
    import_mask_name_text=None,
    import_mask_details_html=None,
    external_import_confirm_check=None,
    align_import_mask_btn=None,
    align_left_btn=None,
    align_right_btn=None,
    align_reset_btn=None,
    align_confirm_btn=None,
    align_cancel_btn=None,
    alignment_status_html=None,
    refresh_import_projects_btn=None,
    preview_import_mask_btn=None,
    import_mask_btn=None,
    import_project_name_text=None,
    save_project_for_import_btn=None,
    active_masks_select=None,
    activate_masks_btn=None,
    clear_active_masks_btn=None,
    active_masks_status_html=None,
    save_preview_mask_btn=None,
    save_preview_apply_btn=None,
    save_preview_add_btn=None,
    context=None,
):
    save_status = dict(mask_save_status or {})
    required_action = save_status.get("required_action")
    if not loaded:
        sections = []
        if mask_help is not None:
            sections.append(mask_help)
        sections.append(html("<i>Load a dataset in Data first to use the Masks tool.</i>"))
        return toolbox_panel(sections)

    current_mask_name = None if context is None else context.app_state.get("current_mask_name")
    project_name = None if context is None else context.app_state.get("current_project")
    pending_preview = None if context is None else context.app_state.get("pending_mask_preview")
    header_sections = [mask_help] if mask_help is not None else []
    if mask_editor_active:
        sections = header_sections + [
            html("<b>Mask editor</b>"),
            _status_badge(
                title="Editing in progress",
                message="Use the tool buttons below, then apply or cancel the current mask edits.",
                tone="unsaved",
            ),
            html(f"<i>Active area: {active_area_label}</i>"),
        ]
    else:
        if has_mask:
            if mask_needs_save:
                status_panel = _status_badge(
                    title="Mask unsaved",
                    message=f"Active mask: <b>{current_mask_name or 'Unsaved mask'}</b>. Save it whenever you want from this panel.",
                    tone="unsaved",
                )
            else:
                status_panel = _status_badge(
                    title="Mask saved",
                    message=f"Active mask: <b>{current_mask_name or 'Saved mask'}</b>.",
                    tone="saved",
                )
        else:
            status_panel = _status_badge(
                title="No active mask",
                message="The whole image is currently active.",
                tone="empty",
            )
        sections = header_sections + [
            status_panel,
            _metric_strip(masked_pixels=active_pixel_count, total_pixels=total_pixel_count),
            html(f"<i>Active area: {active_area_label}</i>"),
        ]
    if not mask_editor_active:
        for button in (create_mask_btn, edit_mask_btn, clear_roi_mask_btn):
            if button is not None:
                button.layout.width = "auto"
                button.layout.min_width = "0"
        sections.extend([
            html("<b>Mask actions</b>"),
            _action_row(create_mask_btn, edit_mask_btn, clear_roi_mask_btn),
        ])
        sections.extend(_pending_preview_controls(
            pending_preview=pending_preview,
            new_project_name_text=new_project_name_text,
            mask_name_text=mask_name_text,
            save_preview_mask_btn=save_preview_mask_btn,
            save_preview_apply_btn=save_preview_apply_btn,
            save_preview_add_btn=save_preview_add_btn,
        ))
        if has_mask:
            if pending_preview is None and mask_needs_save:
                sections.append(html("<b>Save modified mask</b>"))
                if project_name:
                    project_context_msg = f"<i>Saving to current project: <b>{project_name}</b></i>"
                    current_name = context.app_state.get("current_mask_name") if context is not None else None
                    requested_name = getattr(mask_name_text, "value", "")
                    is_update = bool(current_name and str(requested_name).strip() == str(current_name).strip())
                    save_mask_btn.description = "Update Current Mask" if is_update else "Save Mask As..."
                else:
                    project_context_msg = "<i>This session is not saved yet. Enter a new project name and the app will save the project and mask together.</i>"
                    save_mask_btn.description = "Save project + mask" if required_action == "save_project" else "Save Mask As..."
                sections.extend([
                    html(project_context_msg),
                    new_project_name_text,
                    mask_name_text,
                    save_mask_btn,
                ])
    if (not mask_editor_active) and context is not None and context.app_state.get("current_project"):
        sections.extend(_saved_mask_controls(
            active_masks_select=active_masks_select,
            activate_masks_btn=activate_masks_btn,
            clear_active_masks_btn=clear_active_masks_btn,
            active_masks_status_html=active_masks_status_html,
        ))
        if all(widget is not None for widget in (
            import_group_toggle,
            import_project_dd,
            import_mask_dd,
            import_mask_name_text,
            import_mask_details_html,
            external_import_confirm_check,
            align_import_mask_btn,
            align_left_btn,
            align_right_btn,
            align_reset_btn,
            align_confirm_btn,
            align_cancel_btn,
            alignment_status_html,
            refresh_import_projects_btn,
            preview_import_mask_btn,
            import_mask_btn,
        )):
            sections.extend([
                html("<b>Import mask from another project</b>"),
                vbox([
                    refresh_import_projects_btn,
                    import_group_toggle,
                    import_project_dd,
                    import_mask_dd,
                    import_mask_details_html,
                    external_import_confirm_check,
                    import_mask_name_text,
                    preview_import_mask_btn,
                    align_import_mask_btn,
                    alignment_status_html,
                    _action_row(align_left_btn, align_right_btn, align_reset_btn, align_confirm_btn, align_cancel_btn),
                    import_mask_btn,
                ], gap="6px"),
            ])
    elif (not mask_editor_active) and context is not None and context.app_state.get("current_project") in (None, ""):
        if import_project_name_text is not None and save_project_for_import_btn is not None:
            import_project_name_text.layout.width = "100%"
            save_project_for_import_btn.layout.width = "auto"
            save_project_for_import_btn.layout.min_width = "0"
            sections.extend([
                html("<b>Import mask from another project</b>"),
                named_action_prompt(
                    title="Save project first",
                    description="Save project first to import masks.",
                    name_widget=import_project_name_text,
                    action_button=save_project_for_import_btn,
                ),
            ])
    if mask_editor_active and mask_editor_controls_out is not None:
        sections.extend([
            html("<b>Mask editor controls</b>"),
            mask_editor_controls_out,
        ])
    return toolbox_panel(sections)


__all__ = ["build_mask_tab"]
