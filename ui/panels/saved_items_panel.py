"""Saved-analysis review panel."""

from ._shared import html, toolbox_panel, vbox


def build_saved_runs_view(
    *,
    saved_runs_info_html,
    saved_project_dd,
    saved_analysis_run_dd,
    open_saved_analysis_btn,
    saved_run_preview_out,
    context=None,
):
    return toolbox_panel([
        saved_runs_info_html,
        saved_project_dd,
        vbox([saved_analysis_run_dd, open_saved_analysis_btn], gap="6px"),
        saved_run_preview_out,
    ])


__all__ = ["build_saved_runs_view"]
