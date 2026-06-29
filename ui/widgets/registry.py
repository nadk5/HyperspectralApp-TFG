"""Structured widget registry for the notebook app."""

from __future__ import annotations

from dataclasses import dataclass

import ipywidgets as widgets
from matplotlib.colors import ListedColormap


def _make_help_widget(title: str, help_text: str) -> widgets.Widget:
    """Create a panel-header widget with a collapsible ? help block."""
    help_html = widgets.HTML(
        f"<div style='padding:8px 10px;border-radius:6px;background:#f0f7f6;"
        f"border:1px solid #d6e2df;font-size:12px;color:#34474f;line-height:1.5;'>"
        f"{help_text}</div>",
        layout=widgets.Layout(display="none", width="100%"),
    )
    toggle = widgets.ToggleButton(
        value=False,
        description="?",
        tooltip="Show help",
        layout=widgets.Layout(width="26px", height="26px", padding="0", min_width="26px", flex="0 0 26px"),
    )
    toggle.observe(
        lambda change: setattr(help_html.layout, "display", "" if change["new"] else "none"),
        names="value",
    )
    return widgets.VBox(
        [
            widgets.HBox(
                [
                    widgets.HTML(
                        f"<span style='font-weight:700;font-size:13px;color:#1f2d35;'>{title}</span>",
                        layout=widgets.Layout(flex="1 1 auto"),
                    ),
                    toggle,
                ],
                layout=widgets.Layout(align_items="center", width="100%"),
            ),
            help_html,
        ],
        layout=widgets.Layout(gap="4px", width="100%"),
    )


@dataclass(slots=True)
class ShellWidgets:
    main_view_out: widgets.Output
    tool_output_out: widgets.Output
    status_html: widgets.HTML
    summary_html: widgets.HTML
    top_ribbon_out: widgets.Output
    left_sidebar_out: widgets.Output
    active_context_out: widgets.Output
    object_tree_out: widgets.Output
    right_inspector_out: widgets.Output
    workspace_header_out: widgets.Output
    contents_toggle: widgets.ToggleButton
    mode_notice_html: widgets.HTML
    workflow_nav_html: widgets.HTML
    workflow_rail_html: widgets.HTML
    entry_content_out: widgets.Output
    prepare_out: widgets.Output
    analyze_run_out: widgets.Output
    results_out: widgets.Output
    results_action_out: widgets.Output
    saved_run_preview_out: widgets.Output
    next_step_btn: widgets.Button
    close_inspector_btn: widgets.Button
    pin_inspector_btn: widgets.Button
    mode_section: widgets.VBox
    navigation_section: widgets.VBox
    mask_overlay_cmap: ListedColormap


@dataclass(slots=True)
class DataWidgets:
    source_mode: widgets.ToggleButtons
    load_btn: widgets.Button
    load_controls_out: widgets.Output
    excluded_wavelength_ranges_text: widgets.Text
    apply_wavelength_exclusions_btn: widgets.Button
    clear_wavelength_exclusions_btn: widgets.Button
    wavelength_exclusions_status_html: widgets.HTML
    browser_dir_text: widgets.Text
    folder_dd: widgets.Dropdown
    refresh_folders_btn: widgets.Button
    go_into_btn: widgets.Button
    go_up_btn: widgets.Button
    use_raw_btn: widgets.Button
    raw_path_text: widgets.Text
    project_dd: widgets.Dropdown
    mask_dd: widgets.Dropdown
    load_project_mask_btn: widgets.Button


@dataclass(slots=True)
class MaskWidgets:
    mask_help: widgets.Widget
    create_mask_btn: widgets.Button
    edit_mask_btn: widgets.Button
    clear_roi_mask_btn: widgets.Button
    mask_selection_mode_toggle: widgets.ToggleButtons
    mask_mode_toggle: widgets.ToggleButtons
    buffer_pixels_slider: widgets.IntSlider
    recompute_buffer_btn: widgets.Button
    save_project_mode: widgets.ToggleButtons
    save_project_dd: widgets.Dropdown
    new_project_name_text: widgets.Text
    mask_name_text: widgets.Text
    save_mask_btn: widgets.Button
    import_group_toggle: widgets.ToggleButtons
    import_project_dd: widgets.Dropdown
    import_mask_dd: widgets.Dropdown
    import_mask_name_text: widgets.Text
    import_mask_details_html: widgets.HTML
    external_import_confirm_check: widgets.Checkbox
    align_import_mask_btn: widgets.Button
    align_left_btn: widgets.Button
    align_right_btn: widgets.Button
    align_reset_btn: widgets.Button
    align_confirm_btn: widgets.Button
    align_cancel_btn: widgets.Button
    alignment_status_html: widgets.HTML
    refresh_import_projects_btn: widgets.Button
    preview_import_mask_btn: widgets.Button
    import_mask_btn: widgets.Button
    active_masks_select: widgets.SelectMultiple
    activate_masks_btn: widgets.Button
    clear_active_masks_btn: widgets.Button
    active_masks_status_html: widgets.HTML
    save_preview_mask_btn: widgets.Button
    save_preview_apply_btn: widgets.Button
    save_preview_add_btn: widgets.Button


@dataclass(slots=True)
class ClusteringWidgets:
    cluster_project_name_text: widgets.Text
    recovery_project_name_text: widgets.Text
    cluster_count_slider: widgets.IntSlider
    cluster_method_dropdown: widgets.Dropdown
    cluster_method_help_html: widgets.HTML
    cluster_normalize_checkbox: widgets.Checkbox
    cluster_view_toggle: widgets.ToggleButtons
    cluster_show_mean_checkbox: widgets.Checkbox
    cluster_show_mode_checkbox: widgets.Checkbox
    cluster_overlay_alpha_slider: widgets.FloatSlider
    cluster_roi_btn: widgets.Button
    merge_selected_clusters_btn: widgets.Button
    recluster_subset_btn: widgets.Button
    discard_clusters_btn: widgets.Button
    apply_cluster_selection_btn: widgets.Button
    apply_cluster_name_changes_btn: widgets.Button
    use_selected_subset_btn: widgets.Button
    reset_working_subset_btn: widgets.Button
    reset_clustering_btn: widgets.Button
    derived_mask_name_text: widgets.Text
    set_selection_as_active_mask_btn: widgets.Button
    replace_selection_subset_btn: widgets.Button
    selection_replace_mask_dd: widgets.Dropdown
    update_prepared_mask_btn: widgets.Button
    save_prepared_mask_btn: widgets.Button
    saved_cluster_artifact_dd: widgets.Dropdown
    cluster_artifact_name_text: widgets.Text
    load_saved_clustering_btn: widgets.Button
    save_clustering_snapshot_btn: widgets.Button
    update_clustering_snapshot_btn: widgets.Button
    save_project_for_cluster_btn: widgets.Button
    save_pending_project_btn: widgets.Button
    cluster_controls_out: widgets.Output
    clustering_help: widgets.Widget


@dataclass(slots=True)
class CleanupWidgets:
    cleanup_help: widgets.Widget
    cleanup_mode_toggle: widgets.ToggleButtons
    cleanup_source_mask_dd: widgets.Dropdown
    cleanup_cluster_select: widgets.SelectMultiple
    cleanup_select_all_clusters_btn: widgets.Button
    cleanup_deselect_all_clusters_btn: widgets.Button
    cleanup_threshold_mode_toggle: widgets.ToggleButtons
    cleanup_remove_percent_slider: widgets.IntSlider
    cleanup_absolute_threshold_text: widgets.FloatText
    cleanup_apply_step_btn: widgets.Button
    cleanup_undo_btn: widgets.Button
    cleanup_reset_btn: widgets.Button
    cleanup_mask_name_text: widgets.Text
    cleanup_update_mask_btn: widgets.Button
    cleanup_set_active_mask_btn: widgets.Button
    cleanup_save_mask_btn: widgets.Button
    cleanup_replace_subset_btn: widgets.Button
    cleanup_cluster_artifact_name_text: widgets.Text
    cleanup_save_cluster_artifact_btn: widgets.Button
    cleanup_update_cluster_artifact_btn: widgets.Button
    cleanup_project_name_text: widgets.Text
    save_project_for_cleanup_btn: widgets.Button


@dataclass(slots=True)
class DespikingWidgets:
    despiking_help: widgets.Widget
    view_raw_btn: widgets.Button
    run_despiking_btn: widgets.Button
    load_saved_spikes_btn: widgets.Button
    spike_threshold: widgets.FloatText
    spike_threshold_hint: widgets.HTML
    spike_stats_html: widgets.HTML
    spectra_source_selector: widgets.ToggleButtons


@dataclass(slots=True)
class AnalysisWidgets:
    analysis_help: widgets.Widget
    analysis_area_mode: widgets.ToggleButtons
    analysis_orientation: widgets.ToggleButtons
    regions_slider: widgets.IntSlider
    cluster_regions_html: widgets.HTML
    analysis_area_controls_out: widgets.Output
    analysis_checks: dict[str, widgets.Checkbox]
    run_selected_analyses_btn: widgets.Button


@dataclass(slots=True)
class ResultsWidgets:
    results_help: widgets.Widget
    save_analysis_run_btn: widgets.Button
    save_analysis_as_new_btn: widgets.Button
    download_report_btn: widgets.Button
    open_output_folder_btn: widgets.Button


@dataclass(slots=True)
class SavedItemsWidgets:
    saved_project_dd: widgets.Dropdown
    saved_analysis_run_dd: widgets.Dropdown
    open_saved_analysis_btn: widgets.Button
    saved_runs_info_html: widgets.Widget


@dataclass(slots=True)
class AppWidgets:
    shell: ShellWidgets
    data: DataWidgets
    mask: MaskWidgets
    clustering: ClusteringWidgets
    cleanup: CleanupWidgets
    despiking: DespikingWidgets
    analysis: AnalysisWidgets
    results: ResultsWidgets
    saved: SavedItemsWidgets


def create_app_widgets(raw_browser_root: str) -> AppWidgets:
    shell = ShellWidgets(
        main_view_out=widgets.Output(),
        tool_output_out=widgets.Output(),
        status_html=widgets.HTML(),
        summary_html=widgets.HTML(),
        top_ribbon_out=widgets.Output(),
        left_sidebar_out=widgets.Output(),
        active_context_out=widgets.Output(),
        object_tree_out=widgets.Output(),
        right_inspector_out=widgets.Output(),
        workspace_header_out=widgets.Output(),
        contents_toggle=widgets.ToggleButton(
            value=False,
            description="Show contents",
            icon="folder-open",
            tooltip="Show or hide workspace contents",
            layout=widgets.Layout(width="150px"),
        ),
        mode_notice_html=widgets.HTML(),
        workflow_nav_html=widgets.HTML(),
        workflow_rail_html=widgets.HTML(),
        entry_content_out=widgets.Output(),
        prepare_out=widgets.Output(),
        analyze_run_out=widgets.Output(),
        results_out=widgets.Output(),
        results_action_out=widgets.Output(),
        saved_run_preview_out=widgets.Output(),
        next_step_btn=widgets.Button(description="Open Masks", button_style="primary", disabled=True),
        close_inspector_btn=widgets.Button(description="Close", icon="times"),
        pin_inspector_btn=widgets.Button(description="Pin", icon="thumb-tack"),
        mode_section=widgets.VBox([], layout=widgets.Layout(display="none")),
        navigation_section=widgets.VBox([], layout=widgets.Layout(display="none")),
        mask_overlay_cmap=ListedColormap([(0.0, 0.0, 0.0, 0.0), (0.05, 0.58, 0.22, 1.0)]),
    )

    data = DataWidgets(
        source_mode=widgets.ToggleButtons(
            options=[("Raw dataset", "new_raw"), ("Project", "project")],
            value="new_raw",
            description="Open:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "52px"},
        ),
        load_btn=widgets.Button(description="Load dataset", button_style="primary", layout=widgets.Layout(width="100%")),
        load_controls_out=widgets.Output(),
        excluded_wavelength_ranges_text=widgets.Text(
            value="",
            placeholder="e.g. 1350-1450, 1800-1950",
            description="Exclude:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "68px"},
        ),
        apply_wavelength_exclusions_btn=widgets.Button(description="Apply ranges", button_style="primary", layout=widgets.Layout(width="auto")),
        clear_wavelength_exclusions_btn=widgets.Button(description="Clear", layout=widgets.Layout(width="auto")),
        wavelength_exclusions_status_html=widgets.HTML("<i>No wavelength exclusions set.</i>"),
        browser_dir_text=widgets.Text(value=raw_browser_root, description="Dir:", layout=widgets.Layout(width="100%"), style={"description_width": "48px"}),
        folder_dd=widgets.Dropdown(description="Folder:", options=[], layout=widgets.Layout(width="100%"), style={"description_width": "64px"}),
        refresh_folders_btn=widgets.Button(description="Refresh", layout=widgets.Layout(width="100%")),
        go_into_btn=widgets.Button(description="Enter", layout=widgets.Layout(width="100%")),
        go_up_btn=widgets.Button(description="Up", layout=widgets.Layout(width="100%")),
        use_raw_btn=widgets.Button(description="Use selected /raw", button_style="primary", layout=widgets.Layout(width="100%")),
        raw_path_text=widgets.Text(value="", description="Raw folder:", layout=widgets.Layout(width="100%"), style={"description_width": "82px"}),
        project_dd=widgets.Dropdown(description="Project:", layout=widgets.Layout(width="100%"), style={"description_width": "68px"}),
        mask_dd=widgets.Dropdown(description="Mask:", layout=widgets.Layout(width="100%"), style={"description_width": "52px"}),
        load_project_mask_btn=widgets.Button(description="Load mask dataset", button_style="primary", layout=widgets.Layout(width="100%")),
    )

    mask = MaskWidgets(
        mask_help=_make_help_widget(
            "Masks",
            "Create, edit, or import a mask to restrict analysis to a specific region. "
            "Without a mask the whole image is used. Masks can be saved to a project and reused across workflows.",
        ),
        create_mask_btn=widgets.Button(description="Create new mask", button_style="primary", layout=widgets.Layout(width="100%")),
        edit_mask_btn=widgets.Button(description="Edit current mask", layout=widgets.Layout(width="100%")),
        clear_roi_mask_btn=widgets.Button(description="Clear all masks", layout=widgets.Layout(width="100%")),
        mask_selection_mode_toggle=widgets.ToggleButtons(
            options=[("Base mask", "manual"), ("Prepared clusters", "clustered")],
            value="manual",
            description="Prepared:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "82px"},
        ),
        mask_mode_toggle=widgets.ToggleButtons(options=[("Original mask", "original"), ("Buffered mask", "buffered")], value="original", description="Mask mode:"),
        buffer_pixels_slider=widgets.IntSlider(value=0, min=0, max=10, step=1, description="Buffer px:"),
        recompute_buffer_btn=widgets.Button(description="Recompute buffered mask"),
        save_project_mode=widgets.ToggleButtons(
            options=[("Existing", "existing"), ("New", "new")],
            value="existing",
            description="Save to:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "68px"},
        ),
        save_project_dd=widgets.Dropdown(description="Project:", layout=widgets.Layout(width="100%"), style={"description_width": "68px"}),
        new_project_name_text=widgets.Text(value="", placeholder="New project name", description="Project:", layout=widgets.Layout(width="100%"), style={"description_width": "68px"}),
        mask_name_text=widgets.Text(value="", placeholder="Mask name", description="Mask:", layout=widgets.Layout(width="100%"), style={"description_width": "52px"}),
        save_mask_btn=widgets.Button(description="Save mask", button_style="success", layout=widgets.Layout(width="100%")),
        import_group_toggle=widgets.ToggleButtons(
            options=[("Same image / compatible masks", "same_image"), ("Other projects", "other_projects")],
            value="same_image",
            description="Group:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "52px"},
        ),
        import_project_dd=widgets.Dropdown(description="From:", options=[], layout=widgets.Layout(width="100%"), style={"description_width": "52px"}),
        import_mask_dd=widgets.Dropdown(description="Mask:", options=[], layout=widgets.Layout(width="100%"), style={"description_width": "52px"}),
        import_mask_name_text=widgets.Text(value="", placeholder="New mask name", description="Save as:", layout=widgets.Layout(width="100%"), style={"description_width": "72px"}),
        import_mask_details_html=widgets.HTML("<i>Refresh import sources to see compatible and external masks.</i>"),
        external_import_confirm_check=widgets.Checkbox(
            value=False,
            description="I understand this external mask is imported as pixels only; spatial alignment is not guaranteed.",
            indent=False,
            layout=widgets.Layout(width="100%", display="none"),
        ),
        align_import_mask_btn=widgets.Button(description="Align and import", button_style="warning", layout=widgets.Layout(width="100%", display="none")),
        align_left_btn=widgets.Button(description="Move Left", layout=widgets.Layout(width="auto", display="none")),
        align_right_btn=widgets.Button(description="Move Right", layout=widgets.Layout(width="auto", display="none")),
        align_reset_btn=widgets.Button(description="Reset alignment", layout=widgets.Layout(width="auto", display="none")),
        align_confirm_btn=widgets.Button(description="Confirm import", button_style="success", layout=widgets.Layout(width="auto", display="none")),
        align_cancel_btn=widgets.Button(description="Cancel", layout=widgets.Layout(width="auto", display="none")),
        alignment_status_html=widgets.HTML("<i>No mask alignment is active.</i>", layout=widgets.Layout(width="100%", display="none")),
        refresh_import_projects_btn=widgets.Button(description="Refresh import sources", layout=widgets.Layout(width="100%")),
        preview_import_mask_btn=widgets.Button(description="Preview selected mask", layout=widgets.Layout(width="100%")),
        import_mask_btn=widgets.Button(description="Import selected mask", button_style="success", layout=widgets.Layout(width="100%")),
        active_masks_select=widgets.SelectMultiple(
            description="Masks:",
            options=[],
            rows=5,
            layout=widgets.Layout(width="100%"),
            style={"description_width": "52px"},
        ),
        activate_masks_btn=widgets.Button(description="Activate selected", button_style="primary", layout=widgets.Layout(width="100%")),
        clear_active_masks_btn=widgets.Button(description="Clear active masks", layout=widgets.Layout(width="100%")),
        active_masks_status_html=widgets.HTML("<i>No saved masks are active for joint analysis.</i>"),
        save_preview_mask_btn=widgets.Button(description="Save mask", button_style="success", layout=widgets.Layout(width="100%")),
        save_preview_apply_btn=widgets.Button(description="Save mask and apply as current", button_style="primary", layout=widgets.Layout(width="100%")),
        save_preview_add_btn=widgets.Button(description="Save mask and add to active group", layout=widgets.Layout(width="100%")),
    )

    clustering = ClusteringWidgets(
        cluster_project_name_text=widgets.Text(value="", placeholder="New project name", description="Project:", layout=widgets.Layout(width="100%"), style={"description_width": "68px"}),
        recovery_project_name_text=widgets.Text(value="", placeholder="New project name", description="Project:", layout=widgets.Layout(width="100%"), style={"description_width": "68px"}),
        cluster_count_slider=widgets.IntSlider(value=4, min=2, max=8, step=1, description="Initial clusters:", layout=widgets.Layout(width="100%"), style={"description_width": "90px"}),
        cluster_method_dropdown=widgets.Dropdown(
            options=[("K-Means", "kmeans"), ("SAM / spectral angle", "sam")],
            value="kmeans",
            description="Method:",
            layout=widgets.Layout(width="220px"),
            style={"description_width": "58px"},
        ),
        cluster_method_help_html=widgets.HTML(
            "<span style='font-size:12px;color:#555;'>K-Means groups by Euclidean distance in spectral space. "
            "SAM groups by spectral angle and emphasizes spectral shape.</span>",
            layout=widgets.Layout(width="100%"),
        ),
        cluster_normalize_checkbox=widgets.Checkbox(value=True, description="Normalize", indent=False, layout=widgets.Layout(width="120px")),
        cluster_view_toggle=widgets.ToggleButtons(
            options=[("Zoom", "zoom"), ("Full", "full")],
            value="zoom",
            description="View:",
            layout=widgets.Layout(width="auto"),
            style={"description_width": "40px"},
        ),
        cluster_show_mean_checkbox=widgets.Checkbox(value=True, description="Mean", indent=False, layout=widgets.Layout(width="90px")),
        cluster_show_mode_checkbox=widgets.Checkbox(value=True, description="Mode", indent=False, layout=widgets.Layout(width="90px")),
        cluster_overlay_alpha_slider=widgets.FloatSlider(
            value=0.8,
            min=0.15,
            max=1.0,
            step=0.05,
            readout_format=".2f",
            description="Overlay:",
            layout=widgets.Layout(width="220px"),
            style={"description_width": "64px"},
        ),
        cluster_roi_btn=widgets.Button(description="Run clustering", button_style="primary", layout=widgets.Layout(width="100%")),
        merge_selected_clusters_btn=widgets.Button(description="Merge checked clusters", layout=widgets.Layout(width="100%")),
        recluster_subset_btn=widgets.Button(description="Re-cluster selected subset", button_style="primary", layout=widgets.Layout(width="100%")),
        discard_clusters_btn=widgets.Button(description="Delete unchecked clusters", layout=widgets.Layout(width="100%")),
        apply_cluster_selection_btn=widgets.Button(description="Apply cluster selection", button_style="primary", layout=widgets.Layout(width="100%")),
        apply_cluster_name_changes_btn=widgets.Button(description="Apply Name Changes", layout=widgets.Layout(width="100%"), disabled=True),
        use_selected_subset_btn=widgets.Button(description="Use checked as working subset"),
        reset_working_subset_btn=widgets.Button(description="Check all clusters", layout=widgets.Layout(width="100%")),
        reset_clustering_btn=widgets.Button(description="Reset clustering", layout=widgets.Layout(width="100%")),
        derived_mask_name_text=widgets.Text(value="", placeholder="e.g. clean_facade", description="New mask:", layout=widgets.Layout(width="100%"), style={"description_width": "72px"}),
        set_selection_as_active_mask_btn=widgets.Button(description="Save mask and apply as current", button_style="primary", layout=widgets.Layout(width="100%")),
        replace_selection_subset_btn=widgets.Button(description="Save mask and replace current subset", button_style="primary", layout=widgets.Layout(width="100%")),
        selection_replace_mask_dd=widgets.Dropdown(description="Replace:", options=[], layout=widgets.Layout(width="100%"), style={"description_width": "72px"}),
        update_prepared_mask_btn=widgets.Button(description="Update current mask", button_style="warning", layout=widgets.Layout(width="100%")),
        save_prepared_mask_btn=widgets.Button(description="Save Mask As...", button_style="success", layout=widgets.Layout(width="100%")),
        saved_cluster_artifact_dd=widgets.Dropdown(description="Artifact:", options=[], layout=widgets.Layout(width="100%"), style={"description_width": "72px"}),
        cluster_artifact_name_text=widgets.Text(value="", placeholder="Optional artifact name", description="Save as:", layout=widgets.Layout(width="100%"), style={"description_width": "72px"}),
        load_saved_clustering_btn=widgets.Button(description="Load cluster artifact", layout=widgets.Layout(width="100%")),
        save_clustering_snapshot_btn=widgets.Button(description="Save Artifact As...", button_style="success", layout=widgets.Layout(width="100%")),
        update_clustering_snapshot_btn=widgets.Button(description="Update Current Artifact", button_style="warning", layout=widgets.Layout(width="100%")),
        save_project_for_cluster_btn=widgets.Button(description="Save project", button_style="success", layout=widgets.Layout(width="100%")),
        save_pending_project_btn=widgets.Button(description="Save project", button_style="success", layout=widgets.Layout(width="100%")),
        cluster_controls_out=widgets.Output(),
        clustering_help=_make_help_widget(
            "Clustering",
            "Cluster the active pixels into spectral groups using K-Means or SAM spectral angle clustering. "
            "Adjust cluster count, merge or re-cluster subsets, then save the result as a mask or cluster artifact.",
        ),
    )

    cleanup = CleanupWidgets(
        cleanup_help=_make_help_widget(
            "Spectral Cleanup",
            "Remove spectrally deviant pixels from the active mask or selected clusters. "
            "Apply iterative cleanup steps using distance or percentile thresholds, then save the result as a mask or cluster artifact.",
        ),
        cleanup_mode_toggle=widgets.ToggleButtons(
            options=[("Active mask", "mask")],
            value="mask",
            description="Input:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "56px"},
        ),
        cleanup_source_mask_dd=widgets.Dropdown(
            description="Mask to clean:",
            options=[],
            layout=widgets.Layout(width="100%"),
            style={"description_width": "94px"},
        ),
        cleanup_cluster_select=widgets.SelectMultiple(
            description="Clusters:",
            options=[],
            rows=7,
            layout=widgets.Layout(width="100%"),
            style={"description_width": "64px"},
        ),
        cleanup_select_all_clusters_btn=widgets.Button(description="Select all", layout=widgets.Layout(width="100%")),
        cleanup_deselect_all_clusters_btn=widgets.Button(description="Deselect all", layout=widgets.Layout(width="100%")),
        cleanup_threshold_mode_toggle=widgets.ToggleButtons(
            options=[("Absolute distance", "absolute"), ("Percentile", "percentile")],
            value="absolute",
            description="Threshold:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "72px"},
        ),
        cleanup_remove_percent_slider=widgets.IntSlider(
            value=5,
            min=0,
            max=50,
            step=1,
            description="Remove %:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "78px"},
        ),
        cleanup_absolute_threshold_text=widgets.FloatText(
            value=0.0,
            description="Distance >",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "78px"},
        ),
        cleanup_apply_step_btn=widgets.Button(description="Apply cleanup", button_style="warning", layout=widgets.Layout(width="100%")),
        cleanup_undo_btn=widgets.Button(description="Undo", icon="undo", disabled=True, layout=widgets.Layout(width="100%")),
        cleanup_reset_btn=widgets.Button(description="Reset to original input", layout=widgets.Layout(width="100%")),
        cleanup_mask_name_text=widgets.Text(
            value="",
            placeholder="e.g. facade_cleaned",
            description="New mask:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "72px"},
        ),
        cleanup_update_mask_btn=widgets.Button(description="Update current mask", button_style="warning", layout=widgets.Layout(width="100%")),
        cleanup_set_active_mask_btn=widgets.Button(description="Save mask and apply as current", button_style="primary", layout=widgets.Layout(width="100%")),
        cleanup_save_mask_btn=widgets.Button(description="Save mask", button_style="success", layout=widgets.Layout(width="100%")),
        cleanup_replace_subset_btn=widgets.Button(description="Save mask and replace current subset", button_style="primary", layout=widgets.Layout(width="100%")),
        cleanup_cluster_artifact_name_text=widgets.Text(
            value="",
            placeholder="Optional cleaned artifact name",
            description="Save as:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "72px"},
        ),
        cleanup_save_cluster_artifact_btn=widgets.Button(
            description="Save as new cluster artifact",
            button_style="success",
            layout=widgets.Layout(width="100%"),
        ),
        cleanup_update_cluster_artifact_btn=widgets.Button(
            description="Update current cluster artifact",
            button_style="warning",
            layout=widgets.Layout(width="100%"),
        ),
        cleanup_project_name_text=widgets.Text(
            value="",
            placeholder="New project name",
            description="Project:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "68px"},
        ),
        save_project_for_cleanup_btn=widgets.Button(description="Save project", button_style="success", layout=widgets.Layout(width="100%")),
    )

    despiking = DespikingWidgets(
        despiking_help=_make_help_widget(
            "Despiking",
            "Inspect raw spectra for spike artifacts, run automated spike detection and correction, "
            "and choose whether downstream analysis uses the raw or corrected cube.",
        ),
        view_raw_btn=widgets.Button(description="View raw spectra", layout=widgets.Layout(width="100%")),
        run_despiking_btn=widgets.Button(description="Run despiking", layout=widgets.Layout(width="100%")),
        load_saved_spikes_btn=widgets.Button(
            description="Load saved spike diagnostics",
            icon="download",
            layout=widgets.Layout(width="100%"),
        ),
        spike_threshold=widgets.FloatText(value=10.0, description="Threshold:", layout=widgets.Layout(width="100%"), style={"description_width": "76px"}),
        spike_threshold_hint=widgets.HTML("<span style='font-size:12px;color:#555;'>Higher threshold = only stronger spikes are detected.</span>"),
        spike_stats_html=widgets.HTML("<i>No spike statistics yet.</i>"),
        spectra_source_selector=widgets.ToggleButtons(
            options=[("Raw cube", "raw")],
            value="raw",
            description="Active cube:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "96px"},
        ),
    )

    analysis = AnalysisWidgets(
        analysis_help=_make_help_widget(
            "Analysis",
            "Define the analysis area (whole image, automatic subdivision, or cluster-based), "
            "select which analyses to run, then execute them. Results appear in the Results tab.",
        ),
        analysis_area_mode=widgets.ToggleButtons(
            options=[
                ("Whole analysis area", "whole"),
                ("Automatic subdivision", "auto"),
                ("Clustered selection", "selected_clusters"),
            ],
            value="whole",
            description="Area:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "48px"},
        ),
        analysis_orientation=widgets.ToggleButtons(
            options=[("Vertical", "vertical"), ("Horizontal", "horizontal")],
            value="vertical",
            description="Direction:",
            layout=widgets.Layout(width="100%"),
            style={"description_width": "74px"},
        ),
        regions_slider=widgets.IntSlider(value=14, min=2, max=30, step=1, description="Regions:", layout=widgets.Layout(width="100%"), style={"description_width": "68px"}),
        cluster_regions_html=widgets.HTML("<i>Selected clusters will be used as separate analysis regions.</i>"),
        analysis_area_controls_out=widgets.Output(),
        analysis_checks={
            "global_envelope": widgets.Checkbox(value=True, description="Global spectral envelope", indent=False, layout=widgets.Layout(width="100%")),
            "region_overlay": widgets.Checkbox(value=True, description="Region overlay on image", indent=False, layout=widgets.Layout(width="100%")),
            "region_mean": widgets.Checkbox(value=True, description="Mean/mode spectra by region", indent=False, layout=widgets.Layout(width="100%")),
            "region_minmax": widgets.Checkbox(value=True, description="Min-max envelopes by region", indent=False, layout=widgets.Layout(width="100%")),
            "neighbor_diff": widgets.Checkbox(value=True, description="Neighbor difference curves", indent=False, layout=widgets.Layout(width="100%")),
            "vertical_profile": widgets.Checkbox(value=True, description="Vertical spectral profile", indent=False, layout=widgets.Layout(width="100%")),
            "deviation_map": widgets.Checkbox(value=True, description="Pixelwise deviation map", indent=False, layout=widgets.Layout(width="100%")),
        },
        run_selected_analyses_btn=widgets.Button(description="Run selected analyses", button_style="primary", layout=widgets.Layout(width="100%")),
    )

    results = ResultsWidgets(
        results_help=_make_help_widget(
            "Results",
            "Review analysis outputs for the current workflow session. "
            "Save the analysis run to store figures, tables, and metadata, then download the PDF report.",
        ),
        save_analysis_run_btn=widgets.Button(description="Save analysis run", button_style="success", layout=widgets.Layout(width="100%")),
        save_analysis_as_new_btn=widgets.Button(description="Save as new run", layout=widgets.Layout(width="100%")),
        download_report_btn=widgets.Button(description="Download PDF report", layout=widgets.Layout(width="100%")),
        open_output_folder_btn=widgets.Button(description="Open containing folder", layout=widgets.Layout(width="100%")),
    )

    saved = SavedItemsWidgets(
        saved_project_dd=widgets.Dropdown(description="Project:", layout=widgets.Layout(width="100%"), style={"description_width": "68px"}),
        saved_analysis_run_dd=widgets.Dropdown(description="Analysis:", layout=widgets.Layout(width="100%"), style={"description_width": "72px"}),
        open_saved_analysis_btn=widgets.Button(description="Open saved analysis", button_style="primary", layout=widgets.Layout(width="100%")),
        saved_runs_info_html=_make_help_widget(
            "Saved analysis",
            "Open a previously saved analysis result bundle in read-only review mode. "
            "Select a project and run from the dropdowns below.",
        ),
    )

    return AppWidgets(
        shell=shell,
        data=data,
        mask=mask,
        clustering=clustering,
        cleanup=cleanup,
        despiking=despiking,
        analysis=analysis,
        results=results,
        saved=saved,
    )
