"""Small reusable panel builders for the notebook UI.

These helpers deliberately avoid owning callbacks or application state.  They
only assemble widgets passed in by ``app_ui.py`` so the first UI split is
behavior-preserving and low-risk.
"""

import ipywidgets as widgets


def vbox(children, gap="10px"):
    return widgets.VBox(list(children), layout=widgets.Layout(gap=gap))


def hbox(children):
    return widgets.HBox(list(children))


def html(value):
    return widgets.HTML(value)


def build_load_tab(source_mode, load_controls_out, load_btn):
    return vbox([
        html("<b>Step 1 - Load dataset</b><br>Choose how this workflow session should start."),
        vbox([
            html("<b>Dataset source</b>"),
            source_mode,
            load_controls_out,
        ], gap="8px"),
        hbox([load_btn]),
    ])


def build_mask_tab(
    *,
    loaded,
    whole_image_mode,
    has_mask,
    mask_needs_save,
    analysis_target_toggle,
    edit_mask_btn,
    clear_roi_mask_btn,
    mask_mode_toggle,
    buffer_pixels_slider,
    recompute_buffer_btn,
    save_project_mode,
    save_project_dd,
    new_project_name_text,
    mask_name_text,
    save_mask_btn,
    select_rect_mask_btn,
    select_polygon_mask_btn,
):
    if not loaded:
        return vbox([
            html("<b>Step 2 - Mask</b><br>Choose whether to analyze a mask or the whole image."),
            html("<i>Load a dataset in Step 1 to continue.</i>"),
        ])

    sections = [
        html("<b>Step 2 - Mask</b><br>Choose the base region you want to work on. Clustering and despiking happen later in Step 3."),
        analysis_target_toggle,
    ]
    if whole_image_mode:
        sections.append(html("<i>The full image is active for preparation and analysis. No mask drawing is required in this mode.</i>"))
        if has_mask:
            sections.append(html("<i>An existing mask is still available and will be used again if you switch back to mask mode.</i>"))
    elif has_mask:
        sections.extend([
            html(
                "<i>This dataset already has an active mask.</i>"
                if not mask_needs_save
                else "<i>The active mask has unsaved changes.</i>"
            ),
            hbox([edit_mask_btn, clear_roi_mask_btn]),
            hbox([mask_mode_toggle, buffer_pixels_slider, recompute_buffer_btn]),
        ])
        if mask_needs_save:
            sections.extend([
                html("<b>Save active mask</b>"),
                hbox([save_project_mode]),
                hbox([save_project_dd, new_project_name_text, mask_name_text, save_mask_btn]),
            ])
        else:
            sections.append(html("<i>This mask is already saved. Edit it to enable saving again.</i>"))
    else:
        sections.extend([
            html("<b>Create a mask</b>"),
            hbox([select_rect_mask_btn, select_polygon_mask_btn]),
            html("<i>Create a mask to unlock mask options and saving.</i>"),
        ])
    return vbox(sections)


def build_prepare_tab(
    *,
    has_analysis_area,
    has_corrected_cube,
    prepare_help,
    base_summary_html,
    spike_threshold,
    spike_threshold_hint,
    view_raw_btn,
    run_despiking_btn,
    spike_stats_html,
    spectra_source_selector,
    spectrum_display_selector,
    save_corrected_btn,
    cluster_controls_out,
    prepare_out,
):
    save_corrected_btn.layout.display = "" if has_corrected_cube else "none"
    if not has_analysis_area:
        save_corrected_btn.layout.display = "none"
        return vbox([
            prepare_help,
            html("<i>Load a dataset and choose either a mask or whole-image processing in Steps 1-2 before preparing spectra.</i>"),
        ])

    return vbox([
        prepare_help,
        html(base_summary_html),
        vbox([
            html("<b>B. Despiking</b><br><span style='font-size:12px;color:#555;'>Inspect raw spectra, detect spikes, run despiking, and choose whether Step 4 uses raw or corrected spectra.</span>"),
            hbox([spike_threshold, spike_threshold_hint]),
            hbox([view_raw_btn, run_despiking_btn]),
            spike_stats_html,
            spectra_source_selector,
            spectrum_display_selector,
            save_corrected_btn,
        ], gap="8px"),
        cluster_controls_out,
        prepare_out,
    ])


def build_analyze_tab(
    *,
    is_review_analysis,
    has_analysis_area,
    analysis_help,
    analysis_area_mode,
    analysis_area_controls_out,
    analysis_checks,
    run_selected_analyses_btn,
    analyze_run_out,
):
    if is_review_analysis:
        return vbox([
            analysis_help,
            html("<i>Saved analysis review mode does not rerun Step 4. Open a workflow to configure new analyses.</i>"),
        ])
    if not has_analysis_area:
        return vbox([
            analysis_help,
            html("<i>Finish Steps 1-3 after choosing a mask or whole-image processing before configuring analyses.</i>"),
        ])
    return vbox([
        analysis_help,
        vbox([
            html("<b>1. Define where to analyze</b>"),
            analysis_area_mode,
            analysis_area_controls_out,
        ], gap="8px"),
        vbox([
            html("<b>2. Choose what to analyze</b>"),
            vbox(list(analysis_checks.values()), gap="4px"),
        ], gap="8px"),
        vbox([
            html("<b>3. Run analyses</b>"),
            run_selected_analyses_btn,
            analyze_run_out,
        ], gap="8px"),
    ])


def build_results_tab(
    *,
    results_ready,
    is_review_analysis,
    is_from_corrected,
    current_analysis_saved,
    results_help,
    save_analysis_run_btn,
    download_report_btn,
    open_output_folder_btn,
    results_action_out,
    results_out,
):
    if not results_ready:
        return vbox([
            results_help,
            html("<i>Run analyses in Step 4 to populate this step with outputs from the current workflow session.</i>"),
        ])

    if is_review_analysis:
        result_actions = hbox([download_report_btn, open_output_folder_btn])
        result_note = html(
            "<i>Reviewing a saved analysis run. Use the saved report for download or open the run folder for the full saved contents.</i>"
        )
    else:
        result_actions = hbox([download_report_btn, open_output_folder_btn]) if current_analysis_saved else hbox([save_analysis_run_btn])
        if current_analysis_saved:
            result_note = html(
                "<i>This analysis run is already saved. Download the stored PDF report or open the run folder to inspect the saved contents.</i>"
            )
        elif is_from_corrected:
            result_note = html(
                "<i>These outputs are based on a corrected dataset loaded into a new workflow. Save the analysis run to store figures, tables, metadata, and the report in one folder.</i>"
            )
        else:
            result_note = html(
                "<i>These outputs belong to the current workflow session and reflect the current analysis area and spectra choice. Save the analysis run to store the complete result bundle.</i>"
            )

    return vbox([
        results_help,
        result_note,
        result_actions,
        results_action_out,
        results_out,
    ])


def build_saved_runs_view(
    *,
    saved_runs_info_html,
    saved_project_dd,
    saved_run_dd,
    open_saved_run_btn,
    load_saved_as_template_btn,
    saved_analysis_run_dd,
    open_saved_analysis_btn,
    saved_run_preview_out,
):
    return vbox([
        saved_runs_info_html,
        saved_project_dd,
        html("<b>Saved corrected data</b>"),
        hbox([saved_run_dd, open_saved_run_btn, load_saved_as_template_btn]),
        html("<b>Saved analysis</b>"),
        hbox([saved_analysis_run_dd, open_saved_analysis_btn]),
        html("<i>Opening corrected data continues a workflow from prepared data. Opening saved analysis stays in review mode.</i>"),
        saved_run_preview_out,
    ])


def build_workflow_tabs(children, selected_index, titles=None):
    tabs = widgets.Tab(children=list(children))
    for index, title in enumerate(titles or ["1 Load", "2 Mask", "3 Prepare", "4 Analyze", "5 Results"]):
        tabs.set_title(index, title)
    tabs.selected_index = selected_index
    return tabs


__all__ = [
    "build_analyze_tab",
    "build_load_tab",
    "build_mask_tab",
    "build_prepare_tab",
    "build_results_tab",
    "build_saved_runs_view",
    "build_workflow_tabs",
    "hbox",
    "html",
    "vbox",
]
