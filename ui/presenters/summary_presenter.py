"""Summary and analysis-run presentation helpers."""

from __future__ import annotations


def build_session_summary_html(
    *,
    session_kind: str,
    view_context: str,
    source_label: str,
    current_project: str | None,
    analysis_area_label: str,
    region_source_label: str,
    mask_mode_label: str,
    cluster_summary: str,
    spectra_source: str,
    active_pixels_text: str,
    active_cube_text: str,
    next_step: str,
) -> str:
    return (
        "<div style='padding:12px;border:1px solid #ccc;border-radius:8px;background:#fafafa;'>"
        "<div style='font-weight:600;margin-bottom:8px;'>Current session state</div>"
        "<div style='display:grid;grid-template-columns:220px 1fr;gap:4px 12px;'>"
        f"<div><b>Session type</b></div><div>{session_kind}</div>"
        f"<div><b>Currently viewing</b></div><div>{view_context}</div>"
        f"<div><b>Current source</b></div><div>{source_label}</div>"
        f"<div><b>Current project</b></div><div>{current_project or 'None'}</div>"
        f"<div><b>Analysis area</b></div><div>{analysis_area_label}</div>"
        f"<div><b>Region source</b></div><div>{region_source_label}</div>"
        f"<div><b>Mask mode</b></div><div>{mask_mode_label}</div>"
        f"<div><b>Cluster preparation</b></div><div>{cluster_summary}</div>"
        f"<div><b>Spectra source</b></div><div>{spectra_source}</div>"
        f"<div><b>Active area pixels</b></div><div>{active_pixels_text}</div>"
        f"<div><b>Active cube</b></div><div>{active_cube_text}</div>"
        "</div>"
        "<div style='margin-top:10px;padding-top:8px;border-top:1px solid #ddd;'>"
        f"<b>Suggested next action:</b> {next_step}"
        "</div>"
        "</div>"
    )


def build_prepare_base_summary_html(
    *,
    mask_label: str,
    prepared_pixels: int,
    spectra_label: str,
    despike_label: str,
) -> str:
    return (
        "<div style='padding:8px 10px;border:1px solid #e1e6e8;background:#fbfcfd;'>"
        "<b>Input</b><br>"
        f"Region: {mask_label}<br>"
        f"Pixels: {prepared_pixels}<br>"
        f"Spectra: {spectra_label}<br>"
        f"Status: {despike_label}"
        "</div>"
    )


def build_no_analysis_run_html() -> str:
    return "<i>No analysis run yet. Configure the area and selected analyses, then run them to populate Results.</i>"


def build_analysis_step_summary_html(
    *,
    context: dict,
    analysis_area_label: str,
    current_analysis_saved: bool,
    current_analysis_saved_dir: str | None,
    current_analysis_report_path: str | None,
    workflow_mode: str,
) -> str:
    save_note = (
        f"Saved analysis run: {current_analysis_saved_dir}"
        if current_analysis_saved and current_analysis_saved_dir
        else "This analysis run has not been saved yet."
    )
    report_note = (
        f"Saved report: {current_analysis_report_path}"
        if current_analysis_report_path
        else "No saved PDF report available yet."
    )
    mode_note = (
        "Review mode is active. This saved analysis is loaded from disk and is not rerun automatically."
        if workflow_mode == "review_analysis"
        else "Full figures and tables are available in Results."
    )
    area_label = (
        "Whole image"
        if context.get("analysis_target_mode") == "whole_image"
        else context.get("mask_name", analysis_area_label)
    )
    analysis_input = context.get("analysis_input") or {}
    region_mode_label = analysis_input.get("region_mode_label") or context.get("area_mode")
    cluster_names = analysis_input.get("selected_cluster_names") or []
    cluster_summary = ""
    if analysis_input.get("region_mode") == "selected_clusters" and cluster_names:
        cluster_summary = f"<br>Cluster regions: {', '.join(cluster_names)}"
    return (
        "<div style='padding:10px;border:1px solid #ccc;border-radius:8px;background:#fafafa;'>"
        "<b>Latest analysis run</b><br>"
        f"Run id: {context['run_id']}<br>"
        f"Selected analyses: {', '.join(context['selected_analyses'])}<br>"
        f"Analysis area: {area_label}<br>"
        f"Mask mode: {context['mask_mode']}<br>"
        f"Spectra source: {context['spectra_source']}<br>"
        f"Area mode: {region_mode_label}<br>"
        f"Regions: {context['n_regions']}<br>"
        f"{cluster_summary}"
        f"{save_note}<br>"
        f"{report_note}<br>"
        f"{mode_note}"
        "</div>"
    )
