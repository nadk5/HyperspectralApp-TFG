"""Report section and table composition for PDF exports."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from reporting.layout import (
    ACCENT_LIGHT,
    CAPTION_BG,
    PdfFlowLayout,
    format_metric_value,
    normalize_table_data,
    prepare_table,
)
from preprocess.despike import summarize_spikes
from preprocess.despike_diagnostics import build_row_defect_profile
from visualization.despike import summarize_spike_wavelengths


@dataclass(frozen=True)
class FigureSpec:
    key: str
    title: str
    caption: str
    section: str
    priority: int


FIGURE_SPECS = {
    "spike_map": FigureSpec(
        "spike_map",
        "Detected Spike Pixels",
        "Detected spike locations overlaid on the facade image.",
        "Despiking",
        1,
    ),
    "spike_wavelength_summary": FigureSpec(
        "spike_wavelength_summary",
        "Spike Wavelength Summary",
        "Spike frequency summarized as a function of wavelength, with score context per band.",
        "Despiking",
        2,
    ),
    "spike_rows_vs_dominant_wavelength": FigureSpec(
        "spike_rows_vs_dominant_wavelength",
        "Rows vs Dominant Wavelength",
        "Each point shows a row's dominant affected wavelength; point size follows spike count and color follows mean score.",
        "Despiking",
        3,
    ),
    "spike_row_defect_severity": FigureSpec(
        "spike_row_defect_severity",
        "Row Defect Severity",
        "Row-level mean spike score shown with the percentage of affected pixels.",
        "Despiking",
        4,
    ),
    "spike_ordered_row_wavelength_heatmap": FigureSpec(
        "spike_ordered_row_wavelength_heatmap",
        "Ordered Row-Wavelength Heatmap",
        "Spike counts by row and wavelength after selecting the highest-activity rows and wavelengths, then sorting numerically.",
        "Despiking",
        5,
    ),
    "region_overlay": FigureSpec(
        "region_overlay",
        "Region / Cluster Overlay",
        "Spatial partition used for region-wise comparison and downstream analysis.",
        "Clustering & Segmentation",
        1,
    ),
    "global_envelope": FigureSpec(
        "global_envelope",
        "Global Spectral Envelope",
        "Spectral envelope of the selected analysis area with central tendency.",
        "Spectral Analysis",
        1,
    ),
    "region_mean": FigureSpec(
        "region_mean",
        "Region Mean / Mode Spectra",
        "Mean and mode spectra by analysis region.",
        "Spectral Analysis",
        2,
    ),
    "deviation_map": FigureSpec(
        "deviation_map",
        "Spectral Deviation Map",
        "Pixelwise spectral deviation map using the saved reference configuration.",
        "Spectral Analysis",
        3,
    ),
    "region_minmax": FigureSpec(
        "region_minmax",
        "Region Spectral Envelope",
        "Per-region min/max spectral envelope showing within-region variability.",
        "Spectral Analysis",
        4,
    ),
    "neighbor_diff": FigureSpec(
        "neighbor_diff",
        "Region Difference Curves",
        "Difference curves comparing neighboring or pooled region references.",
        "Spectral Analysis",
        5,
    ),
    "vertical_profile": FigureSpec(
        "vertical_profile",
        "Vertical Spectral Profile",
        "Vertical profile of valid facade rows across wavelength bands.",
        "Spectral Analysis",
        6,
    ),
    "region_variability": FigureSpec(
        "region_variability",
        "Region Variability Summary",
        "Within-region variability summary derived from spectral distances.",
        "Spectral Analysis",
        7,
    ),
}


SECTION_DESCRIPTIONS = {
    "Dataset & Context": "Dataset context and saved-run metadata used for this report.",
    "Despiking": "Compact quality-control outputs summarizing spike detection and correction.",
    "Clustering & Segmentation": "Spatial segmentation context and compact cluster-level summary statistics.",
    "Spectral Analysis": "Primary spectral outputs and curated region-level metrics selected for this run.",
}


def _normalize_figure_key(name):
    text = str(name or "").strip()
    if "__" in text:
        return text.split("__", 1)[0]
    return text


def _cover_image(bundle):
    artifacts = ((bundle.get("analysis_result") or {}).get("artifacts", {}) or {})
    false_rgb = artifacts.get("false_rgb")
    analysis_mask = artifacts.get("analysis_mask")
    if false_rgb is None:
        return None
    image = np.asarray(false_rgb)
    if analysis_mask is None:
        return image
    mask = np.asarray(analysis_mask).astype(bool)
    if mask.shape != image.shape[:2]:
        return image
    overlay = image.copy()
    overlay[mask] = np.clip(
        0.72 * overlay[mask] + 0.28 * np.array([0.15, 0.68, 0.32], dtype=overlay.dtype),
        0,
        1,
    )
    return overlay


def _summary_rows(bundle):
    analyses = ", ".join(bundle.get("selected_analyses", [])) or "n/a"
    return [
        ("Project", bundle.get("project_name") or "n/a"),
        ("Mask", bundle.get("mask_name") or "Whole image"),
        ("Run id", bundle.get("run_id") or "n/a"),
        ("Saved", bundle.get("saved_at") or "n/a"),
        ("Spectra source", bundle.get("spectra_source") or "n/a"),
        ("Area mode", bundle.get("area_mode") or "n/a"),
        ("Mask mode", bundle.get("mask_mode") or "n/a"),
        ("Selected analyses", analyses),
    ]


def _curated_figure_count(bundle):
    return sum(len(values) for values in _section_figure_keys(bundle).values())


def _key_result_rows(bundle):
    analysis_result = bundle.get("analysis_result") or {}
    metadata = analysis_result.get("metadata", {}) or {}
    spike_df = bundle.get("spike_outlier_df")
    correction_df = bundle.get("correction_df")
    cluster_counts = metadata.get("cluster_pixel_counts") or {}

    rows = [
        ("Regions analyzed", bundle.get("n_regions") or metadata.get("n_regions") or "n/a"),
        ("Clusters summarized", len(cluster_counts) if cluster_counts else "n/a"),
        ("Selected clusters", len(metadata.get("selected_cluster_ids") or []) or "n/a"),
        ("Figures included in report", _curated_figure_count(bundle)),
    ]
    if spike_df is not None:
        rows.append(("Spike detections", int(len(spike_df))))
    if correction_df is not None:
        successful = int(correction_df["corrected"].sum()) if "corrected" in correction_df.columns else "n/a"
        rows.append(("Successful corrections", successful))
    return rows


def _despike_summary_df(bundle):
    spike_df = bundle.get("spike_outlier_df")
    correction_df = bundle.get("correction_df")
    spike_params = (bundle.get("analysis_result") or {}).get("spike_info", {}).get("parameters", {}) or {}
    if spike_df is None and correction_df is None:
        return pd.DataFrame()

    spike_summary = summarize_spikes(spike_df) if spike_df is not None else {}
    corrected_count = (
        int(correction_df["corrected"].sum())
        if correction_df is not None and "corrected" in correction_df.columns
        else (len(correction_df) if correction_df is not None else 0)
    )
    detection_count = len(spike_df) if spike_df is not None else 0
    correction_rate = (corrected_count / detection_count) if detection_count else np.nan

    return pd.DataFrame([
        {"Metric": "Spikes detected", "Value": detection_count},
        {"Metric": "Successful corrections", "Value": corrected_count},
        {"Metric": "Correction rate", "Value": f"{correction_rate:.1%}" if np.isfinite(correction_rate) else "n/a"},
        {"Metric": "Detection threshold", "Value": spike_params.get("threshold", "n/a")},
        {"Metric": "Strongest spike score", "Value": spike_summary.get("strongest_score")},
        {"Metric": "Median spike score", "Value": spike_summary.get("median_score")},
    ])


def _spike_wavelength_tables(bundle):
    spike_df = bundle.get("spike_outlier_df")
    summary = summarize_spike_wavelengths(spike_df)
    if summary.empty:
        return {"by_wavelength": pd.DataFrame(), "by_count": pd.DataFrame()}

    base = summary.rename(
        columns={
            "worst_wavelength_nm": "Wavelength (nm)",
            "n_spikes": "Spike count",
            "mean_score": "Mean score",
            "max_score": "Max score",
        }
    )
    by_wavelength = prepare_table(
        base,
        columns=["Wavelength (nm)", "Spike count", "Mean score", "Max score"],
        max_rows=16,
    )
    by_count = prepare_table(
        base.sort_values(["Spike count", "Max score", "Wavelength (nm)"], ascending=[False, False, True]),
        columns=["Wavelength (nm)", "Spike count", "Mean score", "Max score"],
        max_rows=12,
    )
    return {"by_wavelength": by_wavelength, "by_count": by_count}


def _row_defect_profile_table(bundle):
    spike_df = bundle.get("spike_outlier_df")
    if spike_df is None or len(spike_df) == 0:
        return pd.DataFrame()
    analysis_mask = ((bundle.get("analysis_result") or {}).get("artifacts", {}) or {}).get("analysis_mask")
    try:
        profile = build_row_defect_profile(spike_df, analysis_mask=analysis_mask)
    except Exception:
        return pd.DataFrame()
    if profile.empty:
        return profile
    return prepare_table(
        profile,
        columns=[
            "Defect label",
            "Row",
            "Total spikes",
            "% affected pixels",
            "Spikes per affected pixel",
            "Dominant wavelength",
            "Dominant wavelength share %",
            "Row consistency score",
            "Mean spike score",
            "Score coefficient of variation",
        ],
        max_rows=14,
    )


def _cluster_summary_df(bundle):
    metadata = (bundle.get("analysis_result") or {}).get("metadata", {}) or {}
    cluster_counts = metadata.get("cluster_pixel_counts") or {}
    if not cluster_counts:
        return pd.DataFrame()

    names = metadata.get("selected_cluster_names") or []
    cluster_ids = metadata.get("selected_cluster_ids") or list(cluster_counts.keys())
    if not cluster_ids:
        cluster_ids = list(cluster_counts.keys())
    total = sum(int(value) for value in cluster_counts.values()) or 1
    rows = []
    for idx, cluster_id in enumerate(cluster_ids):
        count = int(cluster_counts.get(cluster_id, cluster_counts.get(str(cluster_id), 0)))
        rows.append({
            "Cluster": names[idx] if idx < len(names) else f"Cluster {cluster_id}",
            "ID": cluster_id,
            "Pixels": count,
            "ROI %": 100.0 * count / total,
        })
    return pd.DataFrame(rows)


def _region_summary_df(bundle):
    tables = (bundle.get("analysis_result") or {}).get("tables", {}) or {}
    region_summary = normalize_table_data(tables.get("region_summary"))
    if region_summary.empty:
        return region_summary
    preferred = [
        "region",
        "pixel_count",
        "mean_dn_global",
        "mean_distance_to_global_mean",
        "mean_region_variability",
        "cluster_name",
    ]
    rename = {
        "region": "Region",
        "pixel_count": "Pixels",
        "mean_dn_global": "Mean DN",
        "mean_distance_to_global_mean": "Distance to Global Mean",
        "mean_region_variability": "Variability",
        "cluster_name": "Cluster",
    }
    return prepare_table(region_summary, columns=preferred, rename=rename, max_rows=10)


def _analysis_overview_lines(bundle):
    analyses = bundle.get("selected_analyses", [])
    lines = []
    if analyses:
        lines.append(f"Executed analyses: {', '.join(analyses)}.")
    if bundle.get("spectra_source"):
        lines.append(f"Spectra source for this run: {bundle['spectra_source']}.")
    if bundle.get("mask_name"):
        lines.append(f"This report is tied to saved analysis run '{bundle.get('run_id')}' for mask '{bundle.get('mask_name')}'.")
    else:
        lines.append(f"This report is tied to saved whole-image analysis run '{bundle.get('run_id')}'.")
    lines.append("Detailed CSV tables remain available in the saved run folder for traceability and reproducibility.")
    return lines


def write_cover_page(pdf, bundle, *, debug=False):
    layout = PdfFlowLayout(
        pdf,
        title="Hyperspectral Facade Analysis Report",
        subtitle="Curated saved-run report with compact summary metrics and selected visual outputs.",
        debug=debug,
    )
    metadata = [f"{label}: {format_metric_value(value)}" for label, value in _summary_rows(bundle)]
    layout.add_text_block(
        title="Run Metadata",
        paragraphs=metadata,
        facecolor=ACCENT_LIGHT,
        margin_after=0.018,
    )
    hero = _cover_image(bundle)
    if hero is not None:
        layout.add_image_block(hero, title="Facade Preview", max_height=0.40, margin_after=0.018)
    else:
        layout.add_text_block(title="Facade Preview", paragraphs=["No preview image is available."], margin_after=0.018)
    layout.add_text_block(
        title="Executive Context",
        paragraphs=_analysis_overview_lines(bundle),
        facecolor="white",
    )
    layout.save_page()


def write_executive_summary_page(pdf, bundle, *, debug=False):
    layout = PdfFlowLayout(
        pdf,
        title="Executive Summary",
        subtitle="Compact overview of the most relevant outputs retained in this PDF.",
        debug=debug,
    )
    layout.add_text_block(
        title="Run Summary",
        paragraphs=[f"{label}: {format_metric_value(value)}" for label, value in _summary_rows(bundle)[:6]],
        margin_after=0.016,
    )
    layout.add_text_block(
        title="Key Results",
        paragraphs=[f"{label}: {format_metric_value(value)}" for label, value in _key_result_rows(bundle)],
        margin_after=0.016,
    )
    notes = [
        "Key observations from the figures and summary tables can be captured alongside the saved analysis outputs.",
        f"Detailed CSV outputs remain available in the saved run folder: {bundle.get('saved_run_dir') or 'n/a'}",
    ]
    layout.add_text_block(title="Interpretation Notes", paragraphs=notes, facecolor=CAPTION_BG)
    layout.save_page()


def _write_figure_page(pdf, section_title, figure_title, caption, image, *, debug=False):
    layout = PdfFlowLayout(pdf, title=section_title, subtitle=SECTION_DESCRIPTIONS.get(section_title), debug=debug)
    caption_text = f"{figure_title}: {caption}" if caption else figure_title
    layout.add_image_block(image, caption=caption_text, max_height=0.62, margin_after=0.026)
    layout.save_page()


def _write_vector_figure_page(pdf, section_title, figure_title, caption, figure, *, debug=False):
    if figure is None or not hasattr(figure, "savefig"):
        return
    original_facecolor = figure.get_facecolor()
    try:
        figure.set_facecolor("white")
        try:
            figure.tight_layout()
        except Exception:
            pass
        pdf.savefig(figure, bbox_inches="tight", pad_inches=0.35)
    finally:
        try:
            figure.set_facecolor(original_facecolor)
        except Exception:
            pass


def _write_table_page(pdf, section_title, table_title, table_df, note=None, col_widths=None, max_wrap=20, *, debug=False):
    layout = PdfFlowLayout(pdf, title=section_title, subtitle=SECTION_DESCRIPTIONS.get(section_title), debug=debug)
    layout.add_table_block(table_df, title=table_title, note=note, col_widths=col_widths, max_wrap=max_wrap)
    layout.save_page()


def _section_figure_keys(bundle):
    analysis_result = bundle.get("analysis_result") or {}
    figure_keys = set(_normalize_figure_key(key) for key in (analysis_result.get("figure_paths") or {}).keys())
    figure_keys.update(_normalize_figure_key(key) for key in (analysis_result.get("figures") or {}).keys())
    spike_df = bundle.get("spike_outlier_df")
    if spike_df is not None and len(spike_df) > 0:
        figure_keys.update({
            "spike_map",
            "spike_wavelength_summary",
            "spike_rows_vs_dominant_wavelength",
            "spike_row_defect_severity",
            "spike_ordered_row_wavelength_heatmap",
        })

    sections = {
        "Dataset & Context": [],
        "Despiking": [],
        "Clustering & Segmentation": [],
        "Spectral Analysis": [],
    }
    for key in figure_keys:
        spec = FIGURE_SPECS.get(key)
        if spec is None:
            continue
        sections[spec.section].append(key)

    for section in sections:
        sections[section] = sorted(sections[section], key=lambda item: FIGURE_SPECS[item].priority)

    return sections


def _section_tables(bundle):
    tables = {
        "Dataset & Context": [],
        "Despiking": [],
        "Clustering & Segmentation": [],
        "Spectral Analysis": [],
    }

    despike_df = prepare_table(_despike_summary_df(bundle), columns=["Metric", "Value"], max_rows=8)
    if not despike_df.empty:
        tables["Despiking"].append((
            "Despiking Summary",
            despike_df,
            "Detailed spike and correction records remain saved as CSV files in the analysis folder.",
            [0.62, 0.38],
            24,
        ))
    spike_wavelength_df = _spike_wavelength_tables(bundle)
    if spike_wavelength_df["by_wavelength"] is not None and not spike_wavelength_df["by_wavelength"].empty:
        tables["Despiking"].append((
            "Spike Frequency by Wavelength",
            spike_wavelength_df["by_wavelength"],
            "This view is ordered by wavelength to support inspection of spike frequency across the spectrum.",
            [0.28, 0.24, 0.24, 0.24],
            16,
        ))
    if spike_wavelength_df["by_count"] is not None and not spike_wavelength_df["by_count"].empty:
        tables["Despiking"].append((
            "Most Frequent Spike Wavelengths",
            spike_wavelength_df["by_count"],
            "This companion view keeps the highest-frequency spike wavelengths ranked by count.",
            [0.28, 0.24, 0.24, 0.24],
            16,
        ))
    row_defect_df = _row_defect_profile_table(bundle)
    if not row_defect_df.empty:
        tables["Despiking"].append((
            "Row Defect Profile",
            row_defect_df,
            "Labels distinguish row-wide single-band defects, row-wide multi-band defects, localized random noise, severe isolated defects, and mixed cases.",
            None,
            18,
        ))

    cluster_df = prepare_table(
        _cluster_summary_df(bundle),
        columns=["Cluster", "ID", "Pixels", "ROI %"],
        rename={"ROI %": "ROI %"},
        max_rows=8,
    )
    if not cluster_df.empty:
        tables["Clustering & Segmentation"].append((
            "Cluster Summary",
            cluster_df,
            "Cluster counts are summarized here; full clustering artifacts remain saved in the analysis bundle.",
            [0.40, 0.14, 0.22, 0.24],
            16,
        ))

    region_df = _region_summary_df(bundle)
    if not region_df.empty:
        tables["Spectral Analysis"].append((
            "Region Summary",
            region_df,
            "Only the curated region summary is embedded in the PDF. Extended tables remain saved as CSV outputs.",
            None,
            18,
        ))

    return tables


def write_curated_sections(
    pdf,
    bundle,
    *,
    figure_asset_registry,
    asset_image,
    close_generated_assets,
    debug=False,
):
    registry = figure_asset_registry(bundle)
    try:
        figure_keys_by_section = _section_figure_keys(bundle)
        tables_by_section = _section_tables(bundle)
        for section_title in ("Dataset & Context", "Despiking", "Clustering & Segmentation", "Spectral Analysis"):
            figure_keys = figure_keys_by_section.get(section_title) or []
            table_specs = tables_by_section.get(section_title) or []
            if not figure_keys and not table_specs:
                continue
            for key in figure_keys:
                asset = registry.get(key)
                if asset is None:
                    continue
                spec = FIGURE_SPECS.get(key) or FigureSpec(key, key.replace("_", " ").title(), "", section_title, 99)
                if asset[0] in {"owned_figure", "borrowed_figure"} and hasattr(asset[1], "savefig"):
                    _write_vector_figure_page(pdf, section_title, spec.title, spec.caption, asset[1], debug=debug)
                    continue
                image = asset_image(asset)
                if image is None:
                    continue
                _write_figure_page(pdf, section_title, spec.title, spec.caption, image, debug=debug)
            for table_title, table_df, note, col_widths, max_wrap in table_specs:
                _write_table_page(pdf, section_title, table_title, table_df, note=note, col_widths=col_widths, max_wrap=max_wrap, debug=debug)
    finally:
        close_generated_assets(registry)
