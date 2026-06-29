"""Saved analysis run discovery helpers."""

from __future__ import annotations

from copy import deepcopy
import io
import inspect
from dataclasses import dataclass
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reporting.bundle import collect_result_bundle, get_report_path as get_report_path_for_run
from reporting.pdf import ensure_pdf_report
from preprocess.despike import summarize_spikes
from preprocess.despike_diagnostics import build_structured_spike_export_tables
from visualization.despike import (
    plot_detected_spike_map_figure,
    plot_ordered_row_wavelength_heatmap_figure,
    plot_row_defect_severity_figure,
    plot_rows_vs_dominant_wavelength_figure,
    plot_spike_wavelength_summary_figure,
)
from .project_paths import (
    get_analysis_runs_root,
    get_flat_analysis_run_dir,
    get_new_york_timestamp,
    json_ready,
    sanitize_name,
)


@dataclass(slots=True)
class SavedAnalysisDescriptor:
    """Paths that define one canonical saved analysis run folder."""

    run_id: str
    run_dir: str
    metadata_path: str
    summary_path: str
    context_path: str
    figures_dir: str
    tables_dir: str
    dependencies_dir: str
    dependency_masks_dir: str
    dependency_clusters_dir: str
    report_dir: str
    report_path: str | None = None


def get_saved_analysis_descriptor(project_root, project_name, run_id, report_path=None):
    run_dir = get_flat_analysis_run_dir(project_root, project_name, run_id)
    return SavedAnalysisDescriptor(
        run_id=run_id,
        run_dir=run_dir,
        metadata_path=os.path.join(run_dir, "metadata.json"),
        summary_path=os.path.join(run_dir, "summary.json"),
        context_path=os.path.join(run_dir, "context.json"),
        figures_dir=os.path.join(run_dir, "figures"),
        tables_dir=os.path.join(run_dir, "tables"),
        dependencies_dir=os.path.join(run_dir, "dependencies"),
        dependency_masks_dir=os.path.join(run_dir, "dependencies", "masks"),
        dependency_clusters_dir=os.path.join(run_dir, "dependencies", "clusters"),
        report_dir=os.path.join(run_dir, "report"),
        report_path=report_path,
    )


def _figure_variant_assets(figure_name, variant_name, figure):
    png_buffer = io.BytesIO()
    svg_buffer = io.BytesIO()
    try:
        figure.tight_layout()
    except Exception:
        pass
    figure.savefig(png_buffer, format="png", dpi=360, bbox_inches="tight", pad_inches=0.35)
    figure.savefig(svg_buffer, format="svg", bbox_inches="tight", pad_inches=0.35)
    return {
        "figure_name": str(figure_name),
        "variant_name": str(variant_name),
        "png_bytes": png_buffer.getvalue(),
        "svg_bytes": svg_buffer.getvalue(),
    }


def _capture_exportable_figure(figure_name, figure):
    assets = []
    if hasattr(figure, "savefig"):
        assets.append(_figure_variant_assets(figure_name, "default", figure))
        return assets
    export_figure = getattr(figure, "_hyperspectral_export_figure", None)
    if callable(export_figure):
        variants = list(getattr(figure, "_hyperspectral_export_variants", [])) or [{"name": "default"}]
        for variant in variants:
            exported_figure = None
            try:
                exported_figure = _call_export_figure(
                    export_figure,
                    full_view=bool(variant.get("full_view", False)),
                    show_background=bool(variant.get("show_background", False)),
                    scope=variant.get("scope", "whole_active_area"),
                    reference=variant.get("reference", "global_mean"),
                    scale_mode=variant.get("scale_mode", "robust_2_98"),
                )
                if exported_figure is not None and hasattr(exported_figure, "savefig"):
                    assets.append(_figure_variant_assets(figure_name, variant.get("name", "view"), exported_figure))
            finally:
                if exported_figure is not None:
                    plt.close(exported_figure)
    return assets


def _call_export_figure(export_figure, **kwargs):
    try:
        signature = inspect.signature(export_figure)
    except (TypeError, ValueError):
        return export_figure(**kwargs)
    accepts_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_var_kwargs:
        return export_figure(**kwargs)
    supported_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in signature.parameters
    }
    return export_figure(**supported_kwargs)


def build_exportable_analysis_result(analysis_result):
    """Create a durable save/export snapshot independent of live UI figures."""

    analysis_result = analysis_result or {}
    exportable = {
        "figures": {},
        "figure_paths": deepcopy(analysis_result.get("figure_paths", {})),
        "tables": deepcopy(analysis_result.get("tables", {})),
        "metadata": deepcopy(analysis_result.get("metadata", {})),
        "artifacts": deepcopy(analysis_result.get("artifacts", {})),
        "spike_info": deepcopy(analysis_result.get("spike_info", {})),
        "region_data": deepcopy(analysis_result.get("region_data", {})),
    }
    for figure_name, figure in (analysis_result.get("figures") or {}).items():
        variants = _capture_exportable_figure(figure_name, figure)
        if variants:
            exportable["figures"][str(figure_name)] = {
                "type": "export_snapshot",
                "variants": variants,
            }
    return exportable


def save_analysis_figures(figures, figures_dir, run_dir):
    """Save analysis figures and viewer export variants into the run folder."""

    saved_figures = []
    saved_png_figures = []
    for figure_name, figure in (figures or {}).items():
        export_snapshot = figure if isinstance(figure, dict) and figure.get("type") == "export_snapshot" else None
        if export_snapshot is not None:
            variants = export_snapshot.get("variants", [])
            for variant in variants:
                variant_name = variant.get("variant_name", "view")
                base_name = sanitize_name(figure_name)
                if variant_name not in ("", "default"):
                    base_name = f"{base_name}__{sanitize_name(variant_name)}"
                png_path = os.path.join(figures_dir, f"{base_name}.png")
                svg_path = os.path.join(figures_dir, f"{base_name}.svg")
                with open(png_path, "wb") as f:
                    f.write(variant.get("png_bytes", b""))
                with open(svg_path, "wb") as f:
                    f.write(variant.get("svg_bytes", b""))
                saved_png_figures.append(os.path.relpath(png_path, run_dir))
                saved_figures.extend([
                    os.path.relpath(png_path, run_dir),
                    os.path.relpath(svg_path, run_dir),
                ])
            continue
        if hasattr(figure, "savefig"):
            png_path = os.path.join(figures_dir, f"{sanitize_name(figure_name)}.png")
            svg_path = os.path.join(figures_dir, f"{sanitize_name(figure_name)}.svg")
            try:
                figure.tight_layout()
            except Exception:
                pass
            figure.savefig(png_path, dpi=360, bbox_inches="tight", pad_inches=0.35)
            figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.35)
            saved_png_figures.append(os.path.relpath(png_path, run_dir))
            saved_figures.extend([
                os.path.relpath(png_path, run_dir),
                os.path.relpath(svg_path, run_dir),
            ])
        elif hasattr(figure, "_hyperspectral_export_figure"):
            variants = list(getattr(figure, "_hyperspectral_export_variants", [])) or [{"name": "default"}]
            for variant in variants:
                variant_name = variant.get("name", "view")
                exported_figure = _call_export_figure(
                    figure._hyperspectral_export_figure,
                    full_view=bool(variant.get("full_view", False)),
                    show_background=bool(variant.get("show_background", False)),
                    scope=variant.get("scope", "whole_active_area"),
                    reference=variant.get("reference", "global_mean"),
                    scale_mode=variant.get("scale_mode", "robust_2_98"),
                )
                png_path = os.path.join(
                    figures_dir,
                    f"{sanitize_name(figure_name)}__{sanitize_name(variant_name)}.png",
                )
                svg_path = os.path.join(
                    figures_dir,
                    f"{sanitize_name(figure_name)}__{sanitize_name(variant_name)}.svg",
                )
                try:
                    exported_figure.tight_layout()
                except Exception:
                    pass
                exported_figure.savefig(png_path, dpi=360, bbox_inches="tight", pad_inches=0.35)
                exported_figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.35)
                saved_png_figures.append(os.path.relpath(png_path, run_dir))
                saved_figures.extend([
                    os.path.relpath(png_path, run_dir),
                    os.path.relpath(svg_path, run_dir),
                ])
                try:
                    exported_figure.clf()
                except Exception:
                    pass
                plt.close(exported_figure)
    return saved_figures, saved_png_figures


def save_analysis_tables(tables, tables_dir, run_dir):
    """Save analysis tables as CSV and return relative paths plus table metadata."""

    saved_tables = []
    table_metadata = {}
    for table_name, table in (tables or {}).items():
        table_path = os.path.join(tables_dir, f"{sanitize_name(table_name)}.csv")
        if hasattr(table, "columns"):
            table_metadata[str(table_name)] = {
                "columns": [str(col) for col in list(table.columns)],
                "row_count": int(len(table)),
            }
        else:
            table_metadata[str(table_name)] = {
                "columns": [],
                "row_count": None,
            }
        if hasattr(table, "to_csv"):
            table.to_csv(table_path, index=False)
        else:
            pd.DataFrame(table).to_csv(table_path, index=False)
        saved_tables.append(os.path.relpath(table_path, run_dir))
    return saved_tables, table_metadata


def save_structured_analysis_artifacts(
    region_data,
    artifacts,
    dependencies_dir,
    run_dir,
    dependency_masks_dir=None,
    dependency_clusters_dir=None,
):
    """Save reusable structured analysis artifacts without changing their schema."""

    region_data = region_data or {}
    artifacts = artifacts or {}
    saved_structured = []
    dependency_masks_dir = dependency_masks_dir or dependencies_dir
    dependency_clusters_dir = dependency_clusters_dir or dependencies_dir

    region_labels = list(region_data.get("region_labels", []))
    region_labels_path = os.path.join(dependencies_dir, "region_labels.json")
    with open(region_labels_path, "w") as f:
        json.dump(json_ready(region_labels), f, indent=2)
    saved_structured.append(os.path.relpath(region_labels_path, run_dir))

    region_map = region_data.get("region_map")
    if region_map is not None:
        region_map_path = os.path.join(dependencies_dir, "region_map.npy")
        np.save(region_map_path, np.asarray(region_map))
        saved_structured.append(os.path.relpath(region_map_path, run_dir))

    region_masks = region_data.get("region_masks", [])
    if len(region_masks) > 0:
        region_masks_path = os.path.join(dependencies_dir, "region_masks.npz")
        np.savez_compressed(
            region_masks_path,
            **{f"region_{i + 1:03d}": np.asarray(mask).astype(bool) for i, mask in enumerate(region_masks)},
        )
        saved_structured.append(os.path.relpath(region_masks_path, run_dir))

    region_metadata = region_data.get("region_metadata")
    if region_metadata:
        region_metadata_path = os.path.join(dependencies_dir, "region_metadata.json")
        with open(region_metadata_path, "w") as f:
            json.dump(json_ready(region_metadata), f, indent=2)
        saved_structured.append(os.path.relpath(region_metadata_path, run_dir))

    region_definition_metadata = region_data.get("metadata")
    if region_definition_metadata:
        region_definition_metadata_path = os.path.join(dependencies_dir, "region_definition_metadata.json")
        with open(region_definition_metadata_path, "w") as f:
            json.dump(json_ready(region_definition_metadata), f, indent=2)
        saved_structured.append(os.path.relpath(region_definition_metadata_path, run_dir))

    analysis_mask = artifacts.get("analysis_mask")
    if analysis_mask is not None:
        analysis_mask_path = os.path.join(dependency_masks_dir, "analysis_mask.npy")
        np.save(analysis_mask_path, np.asarray(analysis_mask).astype(bool))
        saved_structured.append(os.path.relpath(analysis_mask_path, run_dir))

    active_mask_context = artifacts.get("active_mask_context")
    if active_mask_context:
        active_mask_context_path = os.path.join(dependency_masks_dir, "active_mask_context.json")
        with open(active_mask_context_path, "w") as f:
            json.dump(json_ready(active_mask_context), f, indent=2)
        saved_structured.append(os.path.relpath(active_mask_context_path, run_dir))

    active_mask_origin_map = artifacts.get("active_mask_origin_map")
    if active_mask_origin_map is not None:
        origin_map_path = os.path.join(dependency_masks_dir, "active_mask_origin_map.npy")
        np.save(origin_map_path, np.asarray(active_mask_origin_map).astype(np.int32))
        saved_structured.append(os.path.relpath(origin_map_path, run_dir))

    active_mask_overlap_mask = artifacts.get("active_mask_overlap_mask")
    if active_mask_overlap_mask is not None:
        overlap_mask_path = os.path.join(dependency_masks_dir, "active_mask_overlap_mask.npy")
        np.save(overlap_mask_path, np.asarray(active_mask_overlap_mask).astype(bool))
        saved_structured.append(os.path.relpath(overlap_mask_path, run_dir))

    false_rgb = artifacts.get("false_rgb")
    if false_rgb is not None:
        false_rgb_path = os.path.join(dependencies_dir, "false_rgb.npy")
        np.save(false_rgb_path, np.asarray(false_rgb))
        saved_structured.append(os.path.relpath(false_rgb_path, run_dir))

    deviation_map = artifacts.get("deviation_map")
    if deviation_map is not None:
        deviation_map_path = os.path.join(dependencies_dir, "deviation_map.npy")
        np.save(deviation_map_path, np.asarray(deviation_map))
        saved_structured.append(os.path.relpath(deviation_map_path, run_dir))

    deviation_map_bundle = artifacts.get("deviation_map_bundle")
    if deviation_map_bundle:
        bundle_doc = dict(deviation_map_bundle)
        whole_active_area_map = bundle_doc.pop("whole_active_area_map", None)
        region_global_maps = bundle_doc.pop("region_global_maps", None)
        region_self_maps = bundle_doc.pop("region_self_maps", None)

        deviation_bundle_path = os.path.join(dependencies_dir, "deviation_map_bundle.json")
        with open(deviation_bundle_path, "w") as f:
            json.dump(json_ready(bundle_doc), f, indent=2)
        saved_structured.append(os.path.relpath(deviation_bundle_path, run_dir))

        if whole_active_area_map is not None:
            whole_map_path = os.path.join(dependencies_dir, "deviation_map_whole_active_area.npy")
            np.save(whole_map_path, np.asarray(whole_active_area_map))
            saved_structured.append(os.path.relpath(whole_map_path, run_dir))
        if region_global_maps:
            region_global_path = os.path.join(dependencies_dir, "deviation_map_region_global.npz")
            np.savez_compressed(
                region_global_path,
                **{f"region_{idx + 1:03d}": np.asarray(item) for idx, item in enumerate(region_global_maps)},
            )
            saved_structured.append(os.path.relpath(region_global_path, run_dir))
        if region_self_maps:
            region_self_path = os.path.join(dependencies_dir, "deviation_map_region_self.npz")
            np.savez_compressed(
                region_self_path,
                **{f"region_{idx + 1:03d}": np.asarray(item) for idx, item in enumerate(region_self_maps)},
            )
            saved_structured.append(os.path.relpath(region_self_path, run_dir))

    cluster_dependency = artifacts.get("cluster_region_dependency")
    if cluster_dependency:
        dependency_manifest = dict(cluster_dependency)
        cluster_state = dependency_manifest.pop("cluster_state", None)
        cluster_label_map = dependency_manifest.pop("cluster_label_map", None)
        roi_mask = dependency_manifest.pop("roi_mask", None)
        cluster_mean_spectra = dependency_manifest.pop("cluster_mean_spectra", None)
        cluster_mode_spectra = dependency_manifest.pop("cluster_mode_spectra", None)
        active_mask_origin_map = dependency_manifest.pop("active_mask_origin_map", None)
        active_mask_overlap_mask = dependency_manifest.pop("active_mask_overlap_mask", None)

        dependency_manifest_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency.json")
        with open(dependency_manifest_path, "w") as f:
            json.dump(json_ready(dependency_manifest), f, indent=2)
        saved_structured.append(os.path.relpath(dependency_manifest_path, run_dir))

        if cluster_state is not None:
            dependency_state_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_state.json")
            with open(dependency_state_path, "w") as f:
                json.dump(json_ready(cluster_state), f, indent=2)
            saved_structured.append(os.path.relpath(dependency_state_path, run_dir))
        if cluster_label_map is not None:
            dependency_label_map_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_label_map.npy")
            np.save(dependency_label_map_path, np.asarray(cluster_label_map).astype(np.int32))
            saved_structured.append(os.path.relpath(dependency_label_map_path, run_dir))
        if roi_mask is not None:
            dependency_roi_mask_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_roi_mask.npy")
            np.save(dependency_roi_mask_path, np.asarray(roi_mask).astype(bool))
            saved_structured.append(os.path.relpath(dependency_roi_mask_path, run_dir))
        if cluster_mean_spectra is not None:
            dependency_mean_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_mean_spectra.npy")
            np.save(dependency_mean_path, np.asarray(cluster_mean_spectra))
            saved_structured.append(os.path.relpath(dependency_mean_path, run_dir))
        if cluster_mode_spectra is not None:
            dependency_mode_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_mode_spectra.npy")
            np.save(dependency_mode_path, np.asarray(cluster_mode_spectra))
            saved_structured.append(os.path.relpath(dependency_mode_path, run_dir))
        if active_mask_origin_map is not None:
            dependency_origin_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_origin_map.npy")
            np.save(dependency_origin_path, np.asarray(active_mask_origin_map).astype(np.int32))
            saved_structured.append(os.path.relpath(dependency_origin_path, run_dir))
        if active_mask_overlap_mask is not None:
            dependency_overlap_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_overlap_mask.npy")
            np.save(dependency_overlap_path, np.asarray(active_mask_overlap_mask).astype(bool))
            saved_structured.append(os.path.relpath(dependency_overlap_path, run_dir))

    return saved_structured


def write_analysis_run_documents(descriptor, metadata_doc, summary_doc, context):
    """Write manifest/summary/context JSON documents for a saved analysis run."""

    with open(descriptor.metadata_path, "w") as f:
        json.dump(json_ready(metadata_doc), f, indent=2)
    with open(descriptor.summary_path, "w") as f:
        json.dump(json_ready(summary_doc), f, indent=2)
    with open(descriptor.context_path, "w") as f:
        json.dump(context, f, indent=2)
    return descriptor.metadata_path, descriptor.summary_path, descriptor.context_path


def get_report_path(run_dir, run_id):
    return get_report_path_for_run(run_dir, run_id)


def _build_cluster_region_analysis_input(context, artifacts):
    metadata = dict(context.get("analysis_input") or {})
    dependency = dict((artifacts or {}).get("cluster_region_dependency") or {})
    if context.get("area_mode") != "selected_clusters" and metadata.get("region_mode") != "selected_clusters":
        return metadata or None

    selected_ids = metadata.get("selected_cluster_ids") or dependency.get("selected_cluster_ids") or []
    selected_names = metadata.get("selected_cluster_names") or dependency.get("selected_cluster_names") or []
    selected_colors = metadata.get("selected_cluster_colors") or dependency.get("selected_cluster_colors") or []
    pixel_counts = metadata.get("cluster_pixel_counts") or dependency.get("cluster_pixel_counts") or {}
    return {
        "region_mode": "selected_clusters",
        "region_mode_label": "Selected clustering regions",
        "source_type": metadata.get("source_type") or dependency.get("source_type") or "cluster_artifact",
        "region_source_type": metadata.get("region_source_type") or dependency.get("region_source_type") or "cluster_region",
        "source_scope": metadata.get("source_scope") or dependency.get("source_scope"),
        "source_name": metadata.get("source_name") or dependency.get("source_name"),
        "source_artifact_id": metadata.get("source_artifact_id") or dependency.get("source_artifact_id"),
        "dependency_snapshot_id": metadata.get("dependency_snapshot_id") or dependency.get("dependency_snapshot_id"),
        "selected_cluster_ids": [int(v) for v in selected_ids],
        "selected_cluster_names": list(selected_names),
        "selected_cluster_colors": list(selected_colors),
        "cluster_pixel_counts": json_ready(pixel_counts),
        "source_mask_context": metadata.get("source_mask_context"),
        "source_dataset_name": metadata.get("source_dataset_name"),
        "created_at": metadata.get("created_at") or get_new_york_timestamp(),
    }


def save_analysis_run_to_project(
    project_root,
    project_name,
    mask_name,
    analysis_result,
    analysis_context=None,
    run_id=None,
    spike_outlier_df=None,
    correction_df=None,
    robust_z=None,
    spike_params=None,
    spike_figure_context=None,
):
    """Save one canonical analysis run bundle and its report."""

    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    if analysis_result is None:
        raise ValueError("analysis_result must not be None.")

    analysis_context = {} if analysis_context is None else dict(analysis_context)
    run_id = sanitize_name(
        run_id or analysis_context.get("run_id") or get_new_york_timestamp(),
        default="analysis_run",
    )
    spectra_source = analysis_context.get("spectra_source", "raw")
    runs_root = get_analysis_runs_root(project_root, project_name)
    descriptor = get_saved_analysis_descriptor(project_root, project_name, run_id)
    run_dir = descriptor.run_dir
    if os.path.exists(run_dir):
        raise FileExistsError(f"Analysis run already exists: {run_dir}")

    figures_dir = descriptor.figures_dir
    tables_dir = descriptor.tables_dir
    dependencies_dir = descriptor.dependencies_dir
    dependency_masks_dir = descriptor.dependency_masks_dir
    dependency_clusters_dir = descriptor.dependency_clusters_dir
    report_dir = descriptor.report_dir
    os.makedirs(runs_root, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=False)
    os.makedirs(tables_dir, exist_ok=False)
    os.makedirs(dependencies_dir, exist_ok=False)
    os.makedirs(dependency_masks_dir, exist_ok=False)
    os.makedirs(dependency_clusters_dir, exist_ok=False)
    os.makedirs(report_dir, exist_ok=False)

    saved_figures, saved_png_figures = save_analysis_figures(
        analysis_result.get("figures", {}),
        figures_dir,
        run_dir,
    )
    saved_tables, table_metadata = save_analysis_tables(
        analysis_result.get("tables", {}),
        tables_dir,
        run_dir,
    )

    result_metadata = json_ready(analysis_result.get("metadata", {}))
    context = json_ready(analysis_context)
    region_data = analysis_result.get("region_data", {}) or {}
    artifacts = analysis_result.get("artifacts", {}) or {}
    saved_structured = save_structured_analysis_artifacts(
        region_data,
        artifacts,
        dependencies_dir,
        run_dir,
        dependency_masks_dir=dependency_masks_dir,
        dependency_clusters_dir=dependency_clusters_dir,
    )

    spike_section = {
        "schema_version": 2,
        "included": bool(spike_outlier_df is not None),
        "detailed_metadata_available": False,
        "summary": None,
        "parameters_path": None,
        "robust_z_path": None,
        "spike_table_path": None,
        "correction_table_path": None,
        "figure_refs": [],
    }

    if spike_outlier_df is not None:
        spike_outlier_path = os.path.join(tables_dir, "spike_outlier_df.csv")
        spike_outlier_df.to_csv(spike_outlier_path, index=False)
        saved_tables.append(os.path.relpath(spike_outlier_path, run_dir))
        spike_section["spike_table_path"] = os.path.relpath(spike_outlier_path, run_dir)
        spike_section["summary"] = json_ready(summarize_spikes(spike_outlier_df))
        spike_section["detailed_metadata_available"] = True
        structured_analysis_mask = spike_figure_context.get("analysis_mask") if spike_figure_context else None
        for table_name, table in build_structured_spike_export_tables(
            spike_outlier_df,
            analysis_mask=structured_analysis_mask,
        ).items():
            table_path = os.path.join(tables_dir, f"{table_name}.csv")
            table.to_csv(table_path, index=False)
            saved_tables.append(os.path.relpath(table_path, run_dir))
            table_metadata[str(table_name)] = {
                "columns": [str(col) for col in list(table.columns)],
                "row_count": int(len(table)),
            }
    if correction_df is not None:
        correction_path = os.path.join(tables_dir, "correction_df.csv")
        correction_df.to_csv(correction_path, index=False)
        saved_tables.append(os.path.relpath(correction_path, run_dir))
        spike_section["correction_table_path"] = os.path.relpath(correction_path, run_dir)
        spike_section["detailed_metadata_available"] = True
    if spike_params is not None:
        spike_params_path = os.path.join(dependencies_dir, "spike_parameters.json")
        with open(spike_params_path, "w") as f:
            json.dump(json_ready(spike_params), f, indent=2)
        spike_section["parameters_path"] = os.path.relpath(spike_params_path, run_dir)
        saved_structured.append(os.path.relpath(spike_params_path, run_dir))
        spike_section["detailed_metadata_available"] = True
    if robust_z is not None:
        robust_z_path = os.path.join(dependencies_dir, "robust_z.npy")
        np.save(robust_z_path, np.asarray(robust_z))
        spike_section["robust_z_path"] = os.path.relpath(robust_z_path, run_dir)
        saved_structured.append(os.path.relpath(robust_z_path, run_dir))
        spike_section["detailed_metadata_available"] = True
    if spike_outlier_df is not None and spike_figure_context is not None:
        false_rgb_ctx = spike_figure_context.get("false_rgb")
        analysis_mask_ctx = spike_figure_context.get("analysis_mask")
        spike_figures = []
        if false_rgb_ctx is not None and analysis_mask_ctx is not None:
            spike_figures.append((
                "spike_map",
                plot_detected_spike_map_figure(false_rgb_ctx, analysis_mask_ctx, spike_outlier_df, title="Detected spike pixels"),
            ))
        spike_figures.append((
            "spike_wavelength_summary",
            plot_spike_wavelength_summary_figure(
                spike_outlier_df,
                correction_df=correction_df,
                metadata={"parameters": spike_params or {}},
            ),
        ))
        spike_figures.extend([
            (
                "spike_rows_vs_dominant_wavelength",
                plot_rows_vs_dominant_wavelength_figure(
                    spike_outlier_df,
                    analysis_mask=analysis_mask_ctx,
                ),
            ),
            (
                "spike_row_defect_severity",
                plot_row_defect_severity_figure(
                    spike_outlier_df,
                    analysis_mask=analysis_mask_ctx,
                ),
            ),
            (
                "spike_ordered_row_wavelength_heatmap",
                plot_ordered_row_wavelength_heatmap_figure(spike_outlier_df),
            ),
        ])
        for figure_name, figure in spike_figures:
            png_path = os.path.join(figures_dir, f"{sanitize_name(figure_name)}.png")
            svg_path = os.path.join(figures_dir, f"{sanitize_name(figure_name)}.svg")
            try:
                figure.tight_layout()
            except Exception:
                pass
            figure.savefig(png_path, dpi=360, bbox_inches="tight", pad_inches=0.35)
            figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.35)
            saved_png_rel = os.path.relpath(png_path, run_dir)
            saved_figures.extend([
                saved_png_rel,
                os.path.relpath(svg_path, run_dir),
            ])
            saved_png_figures.append(saved_png_rel)
            spike_section["figure_refs"].append(saved_png_rel)
            try:
                plt.close(figure)
            except Exception:
                pass

    metadata_doc = {
        "run_id": run_id,
        "project_name": str(project_name).strip(),
        "mask_name": mask_name,
        "spectra_source": spectra_source,
        "saved_at": get_new_york_timestamp(),
        "selected_analyses": list(context.get("selected_analyses", result_metadata.get("selected_analyses", []))),
        "area_mode": context.get("area_mode", result_metadata.get("area_mode")),
        "n_regions": context.get("n_regions", result_metadata.get("n_regions")),
        "mask_mode": context.get("mask_mode"),
        "analysis_metadata": result_metadata,
        "analysis_input": _build_cluster_region_analysis_input(context, artifacts),
        "active_mask_context": context.get("active_mask_context") or artifacts.get("active_mask_context"),
        "files": {
            "figures": saved_figures,
            "tables": saved_tables,
            "dependencies": saved_structured,
            "report": [os.path.relpath(get_report_path(run_dir, run_id), run_dir)],
        },
        "table_metadata": table_metadata,
        "spike": spike_section,
    }

    summary_doc = {
        "run_id": run_id,
        "selected_analyses": metadata_doc["selected_analyses"],
        "mask_name": mask_name,
        "spectra_source": spectra_source,
        "saved_at": metadata_doc["saved_at"],
        "area_mode": metadata_doc["area_mode"],
        "n_regions": metadata_doc["n_regions"],
        "analysis_input": metadata_doc["analysis_input"],
        "spike_summary": spike_section.get("summary"),
        "figure_files": [os.path.basename(path) for path in saved_figures],
        "table_files": [os.path.basename(path) for path in saved_tables],
        "report_file": os.path.basename(get_report_path(run_dir, run_id)),
    }

    metadata_path, summary_path, context_path = write_analysis_run_documents(
        descriptor,
        metadata_doc,
        summary_doc,
        context,
    )

    bundle = collect_result_bundle(
        analysis_result=analysis_result,
        analysis_context=analysis_context,
        workflow_mode="new",
        project_name=project_name,
        mask_name=mask_name,
        saved_run_dir=run_dir,
        spike_outlier_df=spike_outlier_df,
        correction_df=correction_df,
        waves=spike_figure_context.get("waves") if spike_figure_context else None,
        cube_original=spike_figure_context.get("cube_original") if spike_figure_context else None,
        cube_corrected=spike_figure_context.get("cube_corrected") if spike_figure_context else None,
    )
    bundle["analysis_result"] = dict(bundle["analysis_result"])
    bundle["analysis_result"]["figure_paths"] = {
        os.path.splitext(os.path.basename(path))[0]: os.path.join(run_dir, path)
        for path in saved_png_figures
    }
    report_path = ensure_pdf_report(bundle, get_report_path(run_dir, run_id))

    return {
        "run_dir": run_dir,
        "run_id": run_id,
        "saved_at": metadata_doc["saved_at"],
        "metadata_path": metadata_path,
        "summary_path": summary_path,
        "context_path": context_path,
        "report_path": report_path,
    }


def ensure_analysis_report(
    project_root,
    project_name,
    run_id,
    analysis_result,
    analysis_context=None,
    mask_name=None,
    workflow_mode="review_analysis",
    saved_run_dir=None,
    spike_outlier_df=None,
    correction_df=None,
    waves=None,
    cube_original=None,
    cube_corrected=None,
):
    """Regenerate a PDF report without rewriting the rest of the saved analysis bundle."""

    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    normalized_run_id = sanitize_name(run_id or get_new_york_timestamp(), default="analysis_run")
    run_dir = saved_run_dir or get_flat_analysis_run_dir(project_root, project_name, normalized_run_id)
    bundle = collect_result_bundle(
        analysis_result=analysis_result,
        analysis_context=analysis_context or {},
        workflow_mode=workflow_mode,
        project_name=project_name,
        mask_name=mask_name,
        saved_run_dir=run_dir,
        spike_outlier_df=spike_outlier_df,
        correction_df=correction_df,
        waves=waves,
        cube_original=cube_original,
        cube_corrected=cube_corrected,
    )
    return ensure_pdf_report(bundle, get_report_path(run_dir, normalized_run_id))


def load_flat_analysis_run(project_root, project_name, run_id):
    """Load one canonical saved analysis run folder."""

    descriptor = get_saved_analysis_descriptor(project_root, project_name, run_id)
    run_dir = descriptor.run_dir
    dependency_root = descriptor.dependencies_dir
    dependency_masks_dir = descriptor.dependency_masks_dir
    dependency_clusters_dir = descriptor.dependency_clusters_dir
    metadata_path = descriptor.metadata_path
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Analysis metadata not found: {metadata_path}")

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    summary = {}
    if os.path.exists(descriptor.summary_path):
        with open(descriptor.summary_path, "r") as f:
            summary = json.load(f)

    context = {}
    if os.path.exists(descriptor.context_path):
        with open(descriptor.context_path, "r") as f:
            context = json.load(f)

    table_metadata = metadata.get("table_metadata", {})
    tables = {}
    if os.path.exists(descriptor.tables_dir):
        for filename in sorted(os.listdir(descriptor.tables_dir)):
            if not filename.endswith(".csv"):
                continue
            table_path = os.path.join(descriptor.tables_dir, filename)
            table_name = os.path.splitext(filename)[0]
            try:
                tables[table_name] = pd.read_csv(table_path)
            except pd.errors.EmptyDataError:
                schema = table_metadata.get(table_name, {})
                tables[table_name] = pd.DataFrame(columns=schema.get("columns", []))

    figure_paths = {}
    if os.path.exists(descriptor.figures_dir):
        for filename in sorted(os.listdir(descriptor.figures_dir)):
            if filename.lower().endswith(".png"):
                figure_paths[os.path.splitext(filename)[0]] = os.path.join(descriptor.figures_dir, filename)

    region_labels = []
    region_labels_path = os.path.join(dependency_root, "region_labels.json")
    if os.path.exists(region_labels_path):
        with open(region_labels_path, "r") as f:
            region_labels = json.load(f)

    region_map = None
    region_map_path = os.path.join(dependency_root, "region_map.npy")
    if os.path.exists(region_map_path):
        region_map = np.load(region_map_path)

    region_metadata = []
    region_metadata_path = os.path.join(dependency_root, "region_metadata.json")
    if os.path.exists(region_metadata_path):
        with open(region_metadata_path, "r") as f:
            region_metadata = json.load(f)

    region_definition_metadata = {}
    region_definition_metadata_path = os.path.join(dependency_root, "region_definition_metadata.json")
    if os.path.exists(region_definition_metadata_path):
        with open(region_definition_metadata_path, "r") as f:
            region_definition_metadata = json.load(f)

    region_masks = []
    region_masks_path = os.path.join(dependency_root, "region_masks.npz")
    if os.path.exists(region_masks_path):
        region_masks_archive = np.load(region_masks_path)
        region_masks = [region_masks_archive[key].astype(bool) for key in sorted(region_masks_archive.files)]

    artifacts = {}
    for artifact_name, filename, loader in (
        ("analysis_mask", "analysis_mask.npy", lambda p: np.load(p).astype(bool)),
        ("active_mask_origin_map", "active_mask_origin_map.npy", lambda p: np.load(p).astype(int)),
        ("active_mask_overlap_mask", "active_mask_overlap_mask.npy", lambda p: np.load(p).astype(bool)),
        ("false_rgb", "false_rgb.npy", np.load),
        ("deviation_map", "deviation_map.npy", np.load),
        ("robust_z", "robust_z.npy", np.load),
    ):
        artifact_dir = dependency_masks_dir if artifact_name in {
            "analysis_mask",
            "active_mask_origin_map",
            "active_mask_overlap_mask",
        } else dependency_root
        artifact_path = os.path.join(artifact_dir, filename)
        if os.path.exists(artifact_path):
            artifacts[artifact_name] = loader(artifact_path)

    active_mask_context_path = os.path.join(dependency_masks_dir, "active_mask_context.json")
    if os.path.exists(active_mask_context_path):
        with open(active_mask_context_path, "r") as f:
            artifacts["active_mask_context"] = json.load(f)

    cluster_dependency_manifest_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency.json")
    if os.path.exists(cluster_dependency_manifest_path):
        with open(cluster_dependency_manifest_path, "r") as f:
            cluster_dependency = json.load(f)
        cluster_dependency_state_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_state.json")
        if os.path.exists(cluster_dependency_state_path):
            with open(cluster_dependency_state_path, "r") as f:
                cluster_dependency["cluster_state"] = json.load(f)
        cluster_dependency_label_map_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_label_map.npy")
        if os.path.exists(cluster_dependency_label_map_path):
            cluster_dependency["cluster_label_map"] = np.load(cluster_dependency_label_map_path).astype(int)
        cluster_dependency_roi_mask_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_roi_mask.npy")
        if os.path.exists(cluster_dependency_roi_mask_path):
            cluster_dependency["roi_mask"] = np.load(cluster_dependency_roi_mask_path).astype(bool)
        cluster_dependency_mean_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_mean_spectra.npy")
        if os.path.exists(cluster_dependency_mean_path):
            cluster_dependency["cluster_mean_spectra"] = np.load(cluster_dependency_mean_path)
        cluster_dependency_mode_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_mode_spectra.npy")
        if os.path.exists(cluster_dependency_mode_path):
            cluster_dependency["cluster_mode_spectra"] = np.load(cluster_dependency_mode_path)
        cluster_dependency_origin_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_origin_map.npy")
        if os.path.exists(cluster_dependency_origin_path):
            cluster_dependency["active_mask_origin_map"] = np.load(cluster_dependency_origin_path).astype(int)
        cluster_dependency_overlap_path = os.path.join(dependency_clusters_dir, "cluster_region_dependency_overlap_mask.npy")
        if os.path.exists(cluster_dependency_overlap_path):
            cluster_dependency["active_mask_overlap_mask"] = np.load(cluster_dependency_overlap_path).astype(bool)
        artifacts["cluster_region_dependency"] = cluster_dependency

    deviation_bundle_path = os.path.join(dependency_root, "deviation_map_bundle.json")
    if os.path.exists(deviation_bundle_path):
        with open(deviation_bundle_path, "r") as f:
            deviation_map_bundle = json.load(f)
        whole_map_path = os.path.join(dependency_root, "deviation_map_whole_active_area.npy")
        if os.path.exists(whole_map_path):
            deviation_map_bundle["whole_active_area_map"] = np.load(whole_map_path)
        region_global_path = os.path.join(dependency_root, "deviation_map_region_global.npz")
        if os.path.exists(region_global_path):
            archive = np.load(region_global_path)
            deviation_map_bundle["region_global_maps"] = [archive[key] for key in sorted(archive.files)]
        region_self_path = os.path.join(dependency_root, "deviation_map_region_self.npz")
        if os.path.exists(region_self_path):
            archive = np.load(region_self_path)
            deviation_map_bundle["region_self_maps"] = [archive[key] for key in sorted(archive.files)]
        artifacts["deviation_map_bundle"] = deviation_map_bundle

    spike_outlier_df = tables.get("spike_outlier_df")
    correction_df = tables.get("correction_df")
    spike_info = dict(metadata.get("spike", {}))
    spike_info.setdefault("included", spike_outlier_df is not None)
    spike_info.setdefault("detailed_metadata_available", spike_outlier_df is not None or correction_df is not None)

    report_path = get_report_path(run_dir, metadata.get("run_id", run_id))
    if not os.path.exists(report_path):
        report_path = None

    return {
        "manifest": metadata,
        "metadata": metadata.get("analysis_metadata", {}),
        "summary": summary,
        "context": context,
        "figure_paths": figure_paths,
        "tables": tables,
        "artifacts": artifacts,
        "spike_info": spike_info,
        "spike_outlier_df": spike_outlier_df,
        "correction_df": correction_df,
        "region_data": {
            "region_labels": region_labels,
            "region_map": region_map,
            "region_masks": region_masks,
            "mode": metadata.get("area_mode"),
            "orientation": metadata.get("analysis_metadata", {}).get("area_orientation"),
            "n_regions": metadata.get("n_regions"),
            "region_metadata": region_metadata,
            "metadata": region_definition_metadata,
        },
        "run_dir": run_dir,
        "run_id": metadata.get("run_id", run_id),
        "report_path": report_path,
    }


def load_saved_analysis_run(project_root, project_name, run_key):
    if project_name is None or str(project_name).strip() == "":
        raise ValueError("Project name is empty.")
    if run_key is None or str(run_key).strip() == "":
        raise ValueError("Run key is empty.")
    return load_flat_analysis_run(project_root, project_name, str(run_key))


def list_saved_analysis_runs(project_root, project_name, mask_name=None, spectra_source=None):
    if project_name is None or str(project_name).strip() == "":
        return []

    analyses_root = get_analysis_runs_root(project_root, project_name)
    if not os.path.exists(analyses_root):
        return []

    runs = []
    for entry in sorted(os.listdir(analyses_root)):
        run_dir = os.path.join(analyses_root, entry)
        if not os.path.isdir(run_dir):
            continue
        metadata_path = os.path.join(run_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            continue
        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
        except Exception:
            metadata = {}
        entry_mask = metadata.get("mask_name")
        entry_spectra = metadata.get("spectra_source")
        run_id = metadata.get("run_id", entry)
        if mask_name is not None and sanitize_name(mask_name, default="mask") != sanitize_name(entry_mask, default="mask"):
            continue
        if spectra_source is not None and sanitize_name(spectra_source, default="raw") != sanitize_name(entry_spectra, default="raw"):
            continue
        label = f"{run_id} | {entry_mask or 'mask'} | {entry_spectra or 'raw'}"
        run_key = entry
        runs.append((label, run_key))
    return runs
