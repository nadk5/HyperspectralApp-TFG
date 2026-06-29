"""Spectral cleanup toolbox panel builders."""

import ipywidgets as widgets

from ._shared import html, project_recovery_prompt, section_divider, section_header, stabilization_warning, toolbox_panel, vbox


def build_spectral_cleanup_tab(
    *,
    has_loaded_dataset,
    cleanup_help,
    input_summary_html,
    threshold_note_html,
    preview_summary_html,
    cleanup_mode_toggle,
    cleanup_source_mask_dd=None,
    cleanup_cluster_select=None,
    cleanup_select_all_clusters_btn=None,
    cleanup_deselect_all_clusters_btn=None,
    cleanup_threshold_mode_toggle,
    cleanup_remove_percent_slider,
    cleanup_absolute_threshold_text,
    cleanup_apply_step_btn,
    cleanup_undo_btn,
    cleanup_reset_btn,
    cleanup_mask_name_text,
    cleanup_update_mask_btn,
    cleanup_set_active_mask_btn,
    cleanup_save_mask_btn,
    cleanup_replace_subset_btn=None,
    cleanup_cluster_artifact_name_text,
    cleanup_save_cluster_artifact_btn,
    cleanup_update_cluster_artifact_btn,
    current_mode,
    threshold_mode,
    preview_ready,
    preview_stale,
    current_project,
    current_cluster_artifact_id=None,
    cleanup_cluster_artifact_save_status=None,
    pending_project_action_kind,
    cleanup_project_name_text,
    save_project_for_cleanup_btn,
    can_replace_active_subset=False,
    context=None,
):
    cluster_artifact_save_status = dict(cleanup_cluster_artifact_save_status or {})
    if not has_loaded_dataset:
        return toolbox_panel([
            cleanup_help,
            html("<i>Load a dataset first. Spectral cleanup works on the active mask or on selected clusters from an active cluster artifact.</i>"),
        ])

    source_controls = [cleanup_mode_toggle]
    if cleanup_source_mask_dd is not None and list(getattr(cleanup_source_mask_dd, "options", []) or []):
        source_controls.append(cleanup_source_mask_dd)
    if current_mode == "clusters" and cleanup_cluster_select is not None:
        cluster_select_controls = [cleanup_cluster_select]
        buttons = [
            button
            for button in (cleanup_select_all_clusters_btn, cleanup_deselect_all_clusters_btn)
            if button is not None
        ]
        if buttons:
            cluster_select_controls.append(vbox(buttons, gap="6px"))
        source_controls.append(vbox([
            html("<b>Cluster cleanup selection</b>"),
            *cluster_select_controls,
        ], gap="6px"))

    for _btn in (cleanup_apply_step_btn, cleanup_undo_btn):
        _btn.layout.width = "auto"
        _btn.layout.min_width = "0"
        _btn.layout.flex = "1 1 auto"

    sections = [
        cleanup_help,
        html(input_summary_html),
        vbox([
            html("<b>Cleanup settings</b>"),
            *source_controls,
            cleanup_threshold_mode_toggle,
            cleanup_remove_percent_slider if threshold_mode == "percentile" else cleanup_absolute_threshold_text,
            html(threshold_note_html),
            section_divider(),
            widgets.Box(
                [cleanup_apply_step_btn, cleanup_undo_btn],
                layout=widgets.Layout(display="flex", flex_flow="row wrap", gap="6px", width="100%"),
            ),
            cleanup_reset_btn,
        ], gap="6px"),
        html(preview_summary_html),
    ]

    if preview_ready and not preview_stale:
        cleanup_update_mask_btn.description = "Update current mask"
        cleanup_save_mask_btn.description = "Save as new mask"
        if current_mode == "clusters":
            cluster_artifact_required_action = cluster_artifact_save_status.get("required_action")
            if cluster_artifact_required_action == "save_cluster_artifact":
                cleanup_save_cluster_artifact_btn.disabled = True
                cleanup_update_cluster_artifact_btn.disabled = True
                cleanup_save_cluster_artifact_btn.description = "Save source artifact first"
            else:
                cleanup_save_cluster_artifact_btn.disabled = False
                cleanup_update_cluster_artifact_btn.disabled = not bool(current_cluster_artifact_id)
                cleanup_save_cluster_artifact_btn.description = "Save as new cluster artifact"
                cleanup_update_cluster_artifact_btn.description = "Update current cluster artifact" if current_cluster_artifact_id else "No current artifact"
            sections.append(vbox([
                section_header("Artifact outputs"),
                cleanup_update_cluster_artifact_btn,
                cleanup_cluster_artifact_name_text,
                cleanup_save_cluster_artifact_btn,
                section_divider(),
                section_header("Mask outputs"),
                cleanup_mask_name_text,
                cleanup_update_mask_btn,
                cleanup_save_mask_btn,
                cleanup_set_active_mask_btn,
                *([cleanup_replace_subset_btn] if cleanup_replace_subset_btn is not None and can_replace_active_subset else []),
            ], gap="6px"))
        else:
            sections.append(vbox([
                section_header("Mask outputs"),
                cleanup_mask_name_text,
                cleanup_update_mask_btn,
                cleanup_save_mask_btn,
                cleanup_set_active_mask_btn,
                *([cleanup_replace_subset_btn] if cleanup_replace_subset_btn is not None and can_replace_active_subset else []),
            ], gap="6px"))

    if current_project in (None, "") and pending_project_action_kind in {
        "save_spectral_cleanup_mask",
        "save_spectral_cleanup_mask_apply_current",
        "save_spectral_cleanup_mask_replace_subset",
        "save_spectral_cleanup_cluster_artifact",
    }:
        sections.append(
            project_recovery_prompt(
                description=(
                    "This cleaned result belongs to an unsaved session. "
                    "Save the project first and the selected cleanup save will continue automatically."
                ),
                project_name_widget=cleanup_project_name_text,
                save_project_button=save_project_for_cleanup_btn,
            )
        )
    elif (
        current_mode == "clusters"
        and cluster_artifact_save_status
        and not cluster_artifact_save_status.get("can_save", True)
        and cluster_artifact_save_status.get("required_action") == "save_cluster_artifact"
    ):
        sections.append(
            stabilization_warning(
                title="Stabilize cluster source first",
                message=cluster_artifact_save_status.get("message") or "Save the current cluster artifact first.",
            )
        )

    return toolbox_panel(sections)


__all__ = ["build_spectral_cleanup_tab"]
