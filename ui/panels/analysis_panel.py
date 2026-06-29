"""Analysis setup toolbox panel builders."""

from ._shared import html, toolbox_panel, vbox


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
    saved_project_dd=None,
    saved_analysis_run_dd=None,
    open_saved_analysis_btn=None,
    saved_run_preview_out=None,
    context=None,
):
    if is_review_analysis:
        return toolbox_panel([
            analysis_help,
            html("<i>Review mode — open a workflow tab to configure new analyses.</i>"),
        ])
    if not has_analysis_area:
        return toolbox_panel([
            analysis_help,
            html("<i>Choose an active mask or whole-image processing before configuring analyses.</i>"),
        ])
    sections = [
        analysis_help,
        vbox([
            html("<b>Analysis area</b>"),
            analysis_area_mode,
            analysis_area_controls_out,
        ], gap="8px"),
        vbox([
            html("<b>Analysis tools</b>"),
            vbox(list(analysis_checks.values()), gap="4px"),
        ], gap="8px"),
        vbox([
            html("<b>Run</b>"),
            run_selected_analyses_btn,
            analyze_run_out,
        ], gap="8px"),
    ]
    if saved_project_dd is not None and saved_analysis_run_dd is not None and open_saved_analysis_btn is not None:
        sections.append(vbox([
            html("<b>Saved analyses</b>"),
            saved_project_dd,
            vbox([saved_analysis_run_dd, open_saved_analysis_btn], gap="6px"),
            saved_run_preview_out,
        ], gap="8px"))
    return toolbox_panel(sections)


def render_analysis_area_controls(
    *,
    output,
    analysis_area_mode,
    analysis_orientation,
    regions_slider,
    cluster_regions_html,
):
    """Render analysis-area controls without owning analysis state."""
    with output:
        from IPython.display import clear_output, display

        clear_output(wait=True)
        if analysis_area_mode.value == "whole":
            display(html("<i>The full current analysis area will be used as one analysis area.</i>"))
        elif analysis_area_mode.value == "auto":
            display(vbox([
                html("<b>Automatic subdivision settings</b>"),
                analysis_orientation,
                regions_slider,
            ], gap="8px"))
        elif analysis_area_mode.value == "selected_clusters":
            display(vbox([
                html("<b>Selected clustering regions</b>"),
                cluster_regions_html,
            ], gap="8px"))


__all__ = ["build_analyze_tab", "render_analysis_area_controls"]
