"""Default analysis runners and registry assembly."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.metrics import (
    build_deviation_map_bundle,
    build_region_dataset,
    compute_neighbor_difference_curves,
    compute_region_global_mean_deviation_curves,
    compute_region_summary_table,
    compute_region_variability_summary,
    compute_vertical_spectral_profile,
    is_cluster_region_set,
)
from analysis.plots import (
    plot_global_deviation_map,
    plot_global_envelope_analysis,
    plot_neighbor_difference_analysis,
    plot_region_global_mean_deviation_analysis,
    plot_region_mean_comparison,
    plot_region_minmax_comparison,
    plot_region_overlay_analysis,
    plot_region_variability_summary,
    plot_vertical_profile_analysis,
)
from analysis.registry import AnalysisDefinition, AnalysisRegistry
from masks.geometry import build_area_definition
from preprocess.despike import extract_masked_spectra


def _run_global_envelope(context):
    context["figures"]["global_envelope"] = plot_global_envelope_analysis(
        context["wavelengths"],
        context["facade_spectra_display"],
        display_mode=context["spectrum_display_mode"],
        excluded_wavelength_ranges=context.get("excluded_wavelength_ranges"),
    )


def _run_region_overlay(context):
    if context.get("false_rgb") is None:
        return
    context["figures"]["region_overlay"] = plot_region_overlay_analysis(
        context["false_rgb"],
        context["analysis_mask"],
        context["region_definition"],
    )


def _run_region_mean(context):
    context["figures"]["region_mean"] = plot_region_mean_comparison(
        context["wavelengths"],
        context["region_data_display"],
        display_mode=context["spectrum_display_mode"],
        excluded_wavelength_ranges=context.get("excluded_wavelength_ranges"),
    )


def _run_region_minmax(context):
    context["figures"]["region_minmax"] = plot_region_minmax_comparison(
        context["wavelengths"],
        context["region_data_display"],
        display_mode=context["spectrum_display_mode"],
        excluded_wavelength_ranges=context.get("excluded_wavelength_ranges"),
    )


def _run_neighbor_diff(context):
    region_data = context["region_data"]
    display_region_data = context.get("region_data_display", region_data)
    if is_cluster_region_set(region_data):
        difference_curves, _ = compute_region_global_mean_deviation_curves(display_region_data)
        context["tables"]["neighbor_difference_summary"] = pd.DataFrame([
            {"region": curve["label"], "comparison": "vs global selected-region mean"}
            for curve in difference_curves
        ])
        context["tables"]["region_variability_summary"] = compute_region_variability_summary(region_data)
        if difference_curves:
            context["figures"]["neighbor_diff"] = plot_region_global_mean_deviation_analysis(
                context["wavelengths"],
                difference_curves,
                excluded_wavelength_ranges=context.get("excluded_wavelength_ranges"),
            )
        if len(region_data) > 0:
            context["figures"]["region_variability"] = plot_region_variability_summary(region_data)
        return

    difference_curves = compute_neighbor_difference_curves(display_region_data)
    context["tables"]["neighbor_difference_summary"] = pd.DataFrame(
        [{"curve": curve["label"]} for curve in difference_curves]
    )
    if difference_curves:
        context["figures"]["neighbor_diff"] = plot_neighbor_difference_analysis(
            context["wavelengths"],
            difference_curves,
            excluded_wavelength_ranges=context.get("excluded_wavelength_ranges"),
        )


def _run_vertical_profile(context):
    vertical_profile_valid, valid_rows = compute_vertical_spectral_profile(
        context["cube"],
        context["analysis_mask"],
    )
    context["tables"]["vertical_profile_rows"] = pd.DataFrame({"row_index": np.where(valid_rows)[0]})
    if vertical_profile_valid.size > 0:
        context["figures"]["vertical_profile"] = plot_vertical_profile_analysis(
            context["wavelengths"],
            vertical_profile_valid,
            excluded_wavelength_ranges=context.get("excluded_wavelength_ranges"),
        )


def _run_deviation_map(context):
    deviation_bundle = build_deviation_map_bundle(
        context["computational_cube"],
        context["analysis_mask"],
        context["region_definition"],
    )
    deviation_map = deviation_bundle["whole_active_area_map"]
    context["artifacts"]["deviation_map"] = deviation_map
    context["artifacts"]["deviation_map_bundle"] = deviation_bundle
    context["metadata"]["deviation_scope"] = deviation_bundle.get("default_scope")
    context["metadata"]["deviation_reference"] = deviation_bundle.get("default_reference")
    context["metadata"]["deviation_color_scale"] = deviation_bundle.get("default_color_scale")
    context["metadata"]["deviation_percentiles"] = deviation_bundle.get("default_percentiles")
    context["figures"]["deviation_map"] = plot_global_deviation_map(
        deviation_map,
        context["analysis_mask"],
        false_rgb=context.get("false_rgb"),
        deviation_map_bundle=deviation_bundle,
        region_definition=context.get("region_definition"),
    )


def build_default_analysis_registry():
    registry = AnalysisRegistry()
    registry.register(AnalysisDefinition("global_envelope", "Global spectral envelope", _run_global_envelope))
    registry.register(AnalysisDefinition("region_overlay", "Region overlay on image", _run_region_overlay))
    registry.register(AnalysisDefinition("region_mean", "Mean/mode spectra by region", _run_region_mean))
    registry.register(AnalysisDefinition("region_minmax", "Min-max envelopes by region", _run_region_minmax))
    registry.register(AnalysisDefinition("neighbor_diff", "Neighbor difference curves", _run_neighbor_diff))
    registry.register(AnalysisDefinition("vertical_profile", "Vertical spectral profile", _run_vertical_profile))
    registry.register(AnalysisDefinition("deviation_map", "Pixelwise deviation map", _run_deviation_map))
    return registry


DEFAULT_ANALYSIS_REGISTRY = build_default_analysis_registry()


def run_selected_analyses(
    cube,
    wavelengths,
    analysis_mask,
    region_definition=None,
    analysis_config=None,
    false_rgb=None,
    included_band_mask=None,
    wavelength_exclusion_metadata=None,
):
    analysis_mask = np.asarray(analysis_mask).astype(bool)
    if region_definition is None:
        region_definition = build_area_definition(analysis_mask, mode="whole")
    if analysis_config is None:
        analysis_config = {}

    selected = analysis_config.get("selected_analyses", [])
    if isinstance(selected, dict):
        selected = [key for key, value in selected.items() if value]

    wavelengths = np.asarray(wavelengths)
    included_band_mask = (
        np.asarray(included_band_mask).astype(bool)
        if included_band_mask is not None
        else np.ones(len(wavelengths), dtype=bool)
    )
    if included_band_mask.shape[0] != len(wavelengths):
        raise ValueError("included_band_mask must match wavelength count.")
    if not included_band_mask.any():
        raise ValueError("included_band_mask excludes every wavelength band.")

    computational_cube = np.asarray(cube)[included_band_mask, ...]
    facade_spectra_display, rows, cols = extract_masked_spectra(cube, analysis_mask)
    facade_spectra, _, _ = extract_masked_spectra(computational_cube, analysis_mask)
    region_data_display = build_region_dataset(cube, region_definition)
    region_data = build_region_dataset(computational_cube, region_definition)
    computational_wavelengths = wavelengths[included_band_mask]

    figures = {}
    tables = {}
    artifacts = {
        "analysis_mask": analysis_mask.copy(),
        "false_rgb": np.asarray(false_rgb) if false_rgb is not None else None,
    }
    metadata = {
        "selected_analyses": list(selected),
        "analysis_mask_pixels": int(analysis_mask.sum()),
        "spectra_source": analysis_config.get("spectra_source"),
        "area_mode": region_definition["mode"],
        "area_orientation": region_definition["orientation"],
        "n_regions": region_definition["n_regions"],
        "spectrum_display_mode": analysis_config.get("spectrum_display_mode", "mean"),
        "region_source_type": (
            region_definition.get("metadata", {}).get("region_source_type")
            or region_definition.get("metadata", {}).get("source_type")
        ),
        "region_source_label": region_definition.get("metadata", {}).get("region_source_label"),
        "source_artifact_id": region_definition.get("metadata", {}).get("source_artifact_id"),
        "selected_cluster_ids": region_definition.get("metadata", {}).get("selected_cluster_ids"),
        "selected_cluster_names": region_definition.get("metadata", {}).get("selected_cluster_names"),
        "selected_cluster_colors": region_definition.get("metadata", {}).get("selected_cluster_colors"),
        "cluster_pixel_counts": region_definition.get("metadata", {}).get("cluster_pixel_counts"),
        "region_labels": region_definition.get("region_labels"),
        "region_colors": [item.get("color") or item.get("cluster_color") for item in region_definition.get("region_metadata", [])],
        "wavelength_exclusion_metadata": dict(wavelength_exclusion_metadata or {}),
    }
    spectrum_display_mode = metadata["spectrum_display_mode"]

    tables["region_summary"] = compute_region_summary_table(region_data)

    workflow_context = {
        "cube": cube,
        "computational_cube": computational_cube,
        "wavelengths": wavelengths,
        "computational_wavelengths": computational_wavelengths,
        "analysis_mask": analysis_mask,
        "region_definition": region_definition,
        "analysis_config": analysis_config,
        "false_rgb": false_rgb,
        "facade_spectra_display": facade_spectra_display,
        "facade_spectra": facade_spectra,
        "rows": rows,
        "cols": cols,
        "region_data": region_data,
        "region_data_display": region_data_display,
        "figures": figures,
        "tables": tables,
        "artifacts": artifacts,
        "metadata": metadata,
        "spectrum_display_mode": spectrum_display_mode,
        "excluded_wavelength_ranges": (
            (wavelength_exclusion_metadata or {}).get("excluded_wavelength_ranges")
            or []
        ),
    }
    for analysis in DEFAULT_ANALYSIS_REGISTRY.selected(selected):
        analysis.run(workflow_context)

    tables["analysis_manifest"] = pd.DataFrame([
        {"key": key, "value": value} for key, value in metadata.items()
    ])

    return {
        "figures": figures,
        "tables": tables,
        "metadata": metadata,
        "artifacts": artifacts,
        "region_data": {
            "region_masks": region_definition["region_masks"],
            "region_labels": region_definition["region_labels"],
            "region_map": region_definition["region_map"],
            "mode": region_definition["mode"],
            "orientation": region_definition["orientation"],
            "n_regions": region_definition["n_regions"],
            "region_metadata": region_definition.get("region_metadata", []),
            "metadata": region_definition.get("metadata", {}),
        },
    }


__all__ = [
    "DEFAULT_ANALYSIS_REGISTRY",
    "build_default_analysis_registry",
    "run_selected_analyses",
]
