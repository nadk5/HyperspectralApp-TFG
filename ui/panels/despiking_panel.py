"""Despiking toolbox panel builders."""

from ._shared import html, toolbox_panel, vbox


def build_despiking_tab(
    *,
    has_analysis_area,
    despiking_help,
    base_summary_html,
    spike_threshold,
    spike_threshold_hint,
    view_raw_btn,
    run_despiking_btn,
    load_saved_spikes_btn,
    spike_stats_html,
    spectra_source_selector,
    context=None,
):
    if not has_analysis_area:
        return toolbox_panel([
            despiking_help,
            html("<i>Load a dataset before despiking spectra. Without a mask, despiking uses the whole image.</i>"),
        ])

    sections = [
        despiking_help,
        html(base_summary_html),
        vbox([
            html("<b>Spike detection and correction</b>"),
            spike_threshold,
            spike_threshold_hint,
            vbox([load_saved_spikes_btn, view_raw_btn, run_despiking_btn], gap="6px"),
            spike_stats_html,
            spectra_source_selector,
        ], gap="8px"),
    ]
    return toolbox_panel(sections)


__all__ = ["build_despiking_tab"]
