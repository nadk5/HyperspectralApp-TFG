"""Results toolbox panel builders."""

import io

import ipywidgets as widgets
from IPython.display import Image as IPyImage, clear_output, display

from app.result_figures import collect_result_figure_entries, normalize_result_figure_entries
from ui.widget_lifecycle import close_transient_widgets, remember_transient_widgets
from preprocess.despike import summarize_spikes
from ui.widgets.spike_viewer import render_spike_stats_html
from ._shared import html, named_action_prompt, project_recovery_prompt, stabilization_warning, toolbox_panel, vbox


def build_results_tab(
    *,
    results_ready,
    is_review_analysis,
    current_analysis_saved,
    current_analysis_saved_meta=None,
    current_project=None,
    analysis_save_status=None,
    pending_project_action_kind=None,
    recovery_project_name_text=None,
    save_pending_project_btn=None,
    results_project_name_text=None,
    results_save_project_btn=None,
    results_mask_name_text=None,
    results_save_mask_btn=None,
    results_artifact_name_text=None,
    results_save_artifact_btn=None,
    results_help,
    save_analysis_run_btn,
    save_analysis_as_new_btn,
    download_report_btn,
    open_output_folder_btn,
    results_action_out,
    results_out,
    saved_project_dd=None,
    saved_analysis_run_dd=None,
    open_saved_analysis_btn=None,
    saved_run_preview_out=None,
    context=None,
):
    save_status = dict(analysis_save_status or {})
    can_save = bool(save_status.get("can_save_analysis_run"))
    required_action = save_status.get("required_action")
    save_analysis_run_btn.disabled = bool(current_analysis_saved) or (
        results_ready and not is_review_analysis and not current_analysis_saved and not can_save
    )
    if current_analysis_saved:
        save_analysis_run_btn.description = "Analysis saved"
    elif required_action == "save_project":
        save_analysis_run_btn.description = "Save project first"
    elif required_action == "save_mask":
        save_analysis_run_btn.description = "Save mask first"
    elif required_action == "save_cluster_artifact":
        save_analysis_run_btn.description = "Save artifact first"
    else:
        save_analysis_run_btn.description = "Save analysis run"
    save_analysis_as_new_btn.disabled = is_review_analysis
    if not results_ready:
        sections = [
            results_help,
            html("<i>Run analyses to populate this tool with outputs from the current workflow session.</i>"),
        ]
        if saved_project_dd is not None and saved_analysis_run_dd is not None and open_saved_analysis_btn is not None:
            sections.extend([
                html("<b>Review saved analysis</b>"),
                saved_project_dd,
                vbox([saved_analysis_run_dd, open_saved_analysis_btn], gap="6px"),
                html("<i>Saved analyses open in read-only review mode.</i>"),
            ])
            if saved_run_preview_out is not None:
                sections.append(saved_run_preview_out)
        return toolbox_panel(sections)

    if is_review_analysis:
        result_actions = vbox([download_report_btn, open_output_folder_btn], gap="6px")
        result_note = html(
            "<i>Reviewing a saved analysis run. Use the saved report for download or open the run folder for the full saved contents.</i>"
        )
    else:
        if current_analysis_saved:
            result_actions = vbox([download_report_btn, open_output_folder_btn, save_analysis_as_new_btn], gap="6px")
        elif required_action == "save_project" and results_project_name_text is not None and results_save_project_btn is not None:
            result_actions = project_recovery_prompt(
                description=(
                    "This analysis run belongs to an unsaved session. "
                    "Save the project first, then analysis-run save will continue here."
                ),
                project_name_widget=results_project_name_text,
                save_project_button=results_save_project_btn,
            )
        elif required_action == "save_mask" and results_mask_name_text is not None and results_save_mask_btn is not None:
            result_actions = named_action_prompt(
                title="Save mask first",
                description=save_status.get("message") or "Save the current mask first before saving this analysis run.",
                name_widget=results_mask_name_text,
                action_button=results_save_mask_btn,
            )
        elif required_action == "save_cluster_artifact" and results_artifact_name_text is not None and results_save_artifact_btn is not None:
            result_actions = named_action_prompt(
                title="Save artifact first",
                description=save_status.get("message") or "Save the current cluster artifact first before saving this analysis run.",
                name_widget=results_artifact_name_text,
                action_button=results_save_artifact_btn,
            )
        else:
            result_actions = save_analysis_run_btn
        if current_analysis_saved:
            saved_meta = dict(current_analysis_saved_meta or {})
            result_note = html(
                "<div style='padding:10px;border:1px solid #d7e3e7;border-radius:8px;background:#f8fbfc;'>"
                "<b>Saved analysis actions</b><br>"
                f"Run name: {saved_meta.get('run_id') or 'n/a'}<br>"
                f"Saved to: {saved_meta.get('run_dir') or 'n/a'}<br>"
                f"Report: {saved_meta.get('report_path') or 'No saved PDF report available yet.'}<br>"
                "This analysis is already saved. Use the actions below to inspect it, download the report, or save as a new run."
                "</div>"
            )
        else:
            result_note = html(
                "<i>These outputs belong to the current workflow session and reflect the current analysis area and spectra choice. Save the analysis run to store the complete result bundle.</i>"
            )

    sections = [
        results_help,
        result_note,
        result_actions,
        results_action_out,
        results_out,
    ]
    if saved_project_dd is not None and saved_analysis_run_dd is not None and open_saved_analysis_btn is not None:
        sections.extend([
            html("<b>Review another saved analysis</b>"),
            saved_project_dd,
            vbox([saved_analysis_run_dd, open_saved_analysis_btn], gap="6px"),
        ])
        if saved_run_preview_out is not None:
            sections.append(saved_run_preview_out)
    return toolbox_panel(sections)


def render_results_view(
    *,
    output,
    context,
    analysis_result,
    analysis_context,
    active_mask,
    false_rgb,
    spike_df,
    correction_df,
    cube_data,
    corrected_cube_data,
    waves,
    spectra_mode,
    analysis_area_label,
    on_render_result_figures=None,
    render_outputs=True,
):
    """Render current or saved analysis results without mutating app state."""
    transient_widgets = []
    close_transient_widgets(output)
    with output:
        clear_output(wait=True)
        if not context.has_results or analysis_result is None:
            display(html("<i>Run analyses to populate this tool with outputs from the current workflow session.</i>"))
            remember_transient_widgets(output, transient_widgets)
            return

        result_context = analysis_context or {}
        analysis_input = result_context.get("analysis_input") or {}
        artifacts = analysis_result.get("artifacts", {})
        result_mask = artifacts.get("analysis_mask", active_mask)
        result_rgb = artifacts.get("false_rgb", false_rgb)
        spike_info = analysis_result.get("spike_info", {})
        save_note = (
            f"Saved analysis run: {context.app_state.get('current_analysis_saved_dir')}"
            if context.app_state.get("current_analysis_saved") and context.app_state.get("current_analysis_saved_dir")
            else "Not saved yet"
        )
        report_note = context.app_state.get("current_analysis_report_path") or "No saved PDF report available yet"
        region_mode_label = analysis_input.get("region_mode_label") or result_context.get("area_mode", "n/a")
        cluster_region_note = ""
        cluster_names = analysis_input.get("selected_cluster_names") or []
        if analysis_input.get("region_mode") == "selected_clusters":
            source_artifact_id = analysis_input.get("source_artifact_id") or "unsaved in-memory clustering"
            cluster_region_note = (
                f"<br>Region source: {region_mode_label}"
                f"<br>Cluster artifact: {source_artifact_id}"
                f"<br>Cluster regions: {', '.join(cluster_names) if cluster_names else 'n/a'}"
            )
        display(html(
            "<div style='padding:10px;border:1px solid #ccc;border-radius:8px;margin-bottom:10px;'>"
            "<b>Analysis summary</b><br>"
            f"Run id: {result_context.get('run_id', 'n/a')}<br>"
            f"Selected analyses: {', '.join(result_context.get('selected_analyses', []))}<br>"
            f"Analysis area: {'Whole image' if result_context.get('analysis_target_mode') == 'whole_image' else result_context.get('mask_name', analysis_area_label)}<br>"
            f"Mask mode: {result_context.get('mask_mode', 'n/a')}<br>"
            f"Spectra source: {result_context.get('spectra_source', 'n/a')}<br>"
            f"Area mode: {region_mode_label}<br>"
            f"Regions: {result_context.get('n_regions', 'n/a')}<br>"
            f"{cluster_region_note}"
            f"Saved state: {save_note}<br>"
            f"Report: {report_note}"
            "</div>"
        ))
        display(html("<b>Spike information</b>"))
        result_figures = []
        if spike_df is not None:
            spike_summary = spike_info.get("summary") or summarize_spikes(spike_df)
            display(html(render_spike_stats_html(spike_summary)))
            spike_params = spike_info.get("parameters")
            if spike_params:
                display(html(
                    "<div style='padding:6px 0;'>"
                    f"Threshold: {spike_params.get('threshold', 'n/a')}<br>"
                    f"Max degree: {spike_params.get('max_degree', 'n/a')}<br>"
                    f"Half window: {spike_params.get('half_window', 'n/a')}"
                    "</div>"
                ))
            if correction_df is not None and hasattr(correction_df, "__len__"):
                corrected_count = (
                    int(correction_df["corrected"].sum())
                    if "corrected" in correction_df.columns else len(correction_df)
                )
                display(html(
                    f"<div style='padding:8px 0;'><b>Despiking information</b><br>"
                    f"Corrected spike records: {corrected_count}</div>"
                ))
            _render_spike_tables(spike_df, correction_df, transient_widgets=transient_widgets)
        elif spike_info.get("included") is False:
            display(html("<i>Spike analysis not included in this run.</i>"))
        else:
            display(html("<i>Detailed spike metadata is unavailable for this run.</i>"))

        if render_outputs:
            result_figures.extend(
                figure
                for _, figure in normalize_result_figure_entries(
                    collect_result_figure_entries(
                        analysis_result=analysis_result,
                        analysis_context=result_context,
                        active_mask=active_mask,
                        false_rgb=false_rgb,
                        spike_df=spike_df,
                        cube_data=cube_data,
                        corrected_cube_data=corrected_cube_data,
                        waves=waves,
                        render_outputs=render_outputs,
                        include_representative_spikes=False,
                    ),
                    full_view=False,
                    show_background=False,
                )
            )
            saved_figure_assets = _build_saved_figure_assets(
                analysis_result.get("figure_paths", {}),
                transient_widgets=transient_widgets,
            )
            if saved_figure_assets is not None:
                result_figures.append(saved_figure_assets)
        if result_figures:
            if on_render_result_figures is not None:
                on_render_result_figures("Results output", result_figures)
            else:
                for figure in result_figures:
                    _display_result_figure(figure)
        for name, table in analysis_result.get("tables", {}).items():
            display(html(f"<b>{name.replace('_', ' ').title()}</b>"))
            display(table)
        remember_transient_widgets(output, transient_widgets)


def _render_spike_tables(spike_df, correction_df, *, transient_widgets=None):
    spike_tables = [("Detected spikes table", spike_df)]
    if correction_df is not None:
        spike_tables.append(("Despiking correction table", correction_df))
    children = []
    for title, table in spike_tables:
        out = widgets.Output()
        with out:
            display(table)
        title_widget = html(f"<b>{title}</b>")
        box = widgets.VBox([title_widget, out], layout=widgets.Layout(gap="6px"))
        children.append(box)
        if transient_widgets is not None:
            transient_widgets.extend([out, title_widget, box])
    if children:
        accordion = widgets.Accordion(children=children)
        for idx, (title, _) in enumerate(spike_tables):
            accordion.set_title(idx, title)
        display(accordion)
        if transient_widgets is not None:
            transient_widgets.append(accordion)


def _build_saved_figure_assets(figure_paths, *, transient_widgets=None):
    if not figure_paths:
        return None
    children = []
    for name in figure_paths.keys():
        title_widget = html(f"<b>{name.replace('_', ' ').title()}</b>")
        image_out = widgets.Output()
        child = widgets.VBox([title_widget, image_out], layout=widgets.Layout(gap="4px"))
        children.append(child)
        if transient_widgets is not None:
            transient_widgets.extend([title_widget, image_out, child])
    image_list = widgets.VBox(children, layout=widgets.Layout(gap="8px"))
    for child, (_, figure_path) in zip(image_list.children, figure_paths.items()):
        with child.children[1]:
            display(IPyImage(filename=figure_path))
    image_accordion = widgets.Accordion(children=[image_list])
    image_accordion.set_title(0, "Saved figure files")
    if transient_widgets is not None:
        transient_widgets.extend([image_list, image_accordion])
    return image_accordion


def _display_result_figure(figure):
    if isinstance(figure, widgets.Widget):
        display(figure)
        return
    export_figure = getattr(figure, "_hyperspectral_export_figure", None)
    if callable(export_figure):
        try:
            figure = export_figure(full_view=False, show_background=False)
        except Exception:
            pass
    if hasattr(figure, "savefig"):
        image_bytes = io.BytesIO()
        figure.savefig(image_bytes, format="png", dpi=160, bbox_inches="tight")
        image_bytes.seek(0)
        display(IPyImage(data=image_bytes.getvalue()))
        return
    display(figure)
__all__ = ["build_results_tab", "render_results_view"]
