"""Shared figure collection and normalization for Results and PDF export."""

from __future__ import annotations

from analysis.plots import plot_global_deviation_map, plot_region_overlay_analysis
from visualization.despike import (
    plot_detected_spike_map_figure,
    plot_ordered_row_wavelength_heatmap_figure,
    plot_representative_spike_spectra_figure,
    plot_row_defect_severity_figure,
    plot_rows_vs_dominant_wavelength_figure,
    plot_spike_wavelength_summary_figure,
)


def resolve_export_figure(item, *, full_view=False, show_background=False):
    if item is None:
        return None
    export_figure = getattr(item, "_hyperspectral_export_figure", None)
    if callable(export_figure):
        try:
            return export_figure(full_view=full_view, show_background=show_background)
        except Exception:
            return item
    return item


def collect_result_figure_entries(
    *,
    analysis_result,
    analysis_context,
    active_mask,
    false_rgb,
    spike_df,
    cube_data,
    corrected_cube_data,
    waves,
    render_outputs=True,
    include_representative_spikes=True,
):
    if not render_outputs or analysis_result is None:
        return []

    result_context = analysis_context or {}
    artifacts = analysis_result.get("artifacts", {})
    result_mask = artifacts.get("analysis_mask", active_mask)
    result_rgb = artifacts.get("false_rgb", false_rgb)
    wavelength_metadata = (analysis_result.get("metadata") or {}).get("wavelength_exclusion_metadata") or {}
    excluded_wavelength_ranges = wavelength_metadata.get("excluded_wavelength_ranges") or []
    entries = []

    if spike_df is not None and result_rgb is not None and result_mask is not None:
        entries.append((
            "spike_map",
            plot_detected_spike_map_figure(result_rgb, result_mask, spike_df, title="Detected spike pixels"),
        ))
    if (
        spike_df is not None
        and result_context.get("source_kind") != "saved_analysis_run"
        and result_rgb is not None
        and result_mask is not None
    ):
        entries.append(("spike_wavelength_summary", plot_spike_wavelength_summary_figure(spike_df)))
        entries.extend([
            (
                "spike_rows_vs_dominant_wavelength",
                plot_rows_vs_dominant_wavelength_figure(spike_df, analysis_mask=result_mask),
            ),
            (
                "spike_row_defect_severity",
                plot_row_defect_severity_figure(spike_df, analysis_mask=result_mask),
            ),
            (
                "spike_ordered_row_wavelength_heatmap",
                plot_ordered_row_wavelength_heatmap_figure(spike_df),
            ),
        ])
        if include_representative_spikes and cube_data is not None and waves is not None:
            entries.append((
                "spike_representative_spectra",
                plot_representative_spike_spectra_figure(
                    waves,
                    cube_data,
                    spike_df,
                    cube_corrected=corrected_cube_data,
                    top_n=3,
                    excluded_wavelength_ranges=excluded_wavelength_ranges,
                ),
            ))

    region_data = analysis_result.get("region_data", {})
    if (
        result_context.get("source_kind") == "saved_analysis_run"
        and result_rgb is not None
        and result_mask is not None
        and region_data.get("region_map") is not None
    ):
        region_definition = {
            "mode": region_data.get("mode", result_context.get("area_mode")),
            "orientation": region_data.get("orientation"),
            "n_regions": region_data.get("n_regions", result_context.get("n_regions")),
            "region_masks": region_data.get("region_masks", []),
            "region_labels": region_data.get("region_labels", []),
            "region_map": region_data.get("region_map"),
            "region_metadata": region_data.get("region_metadata", []),
        }
        entries.append(("region_overlay", plot_region_overlay_analysis(result_rgb, result_mask, region_definition)))

    deviation_map = artifacts.get("deviation_map")
    deviation_map_bundle = artifacts.get("deviation_map_bundle")
    if (
        result_context.get("source_kind") == "saved_analysis_run"
        and deviation_map is not None
        and result_mask is not None
    ):
        entries.append((
            "deviation_map",
            plot_global_deviation_map(
                deviation_map,
                result_mask,
                false_rgb=result_rgb,
                deviation_map_bundle=deviation_map_bundle,
                region_definition=region_data if region_data else None,
            ),
        ))

    for name, figure in (analysis_result.get("figures") or {}).items():
        entries.append((str(name), figure))
    return entries


def normalize_result_figure_entries(entries, *, full_view=False, show_background=False):
    normalized = []
    for key, item in entries:
        resolved = resolve_export_figure(item, full_view=full_view, show_background=show_background)
        if resolved is not None:
            normalized.append((str(key), resolved))
    return normalized
