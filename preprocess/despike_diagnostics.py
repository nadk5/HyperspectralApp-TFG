"""Structured diagnostics derived from detected spike records."""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_STRUCTURED_SPIKE_COLUMNS = {
    "row",
    "col",
    "worst_band_index",
    "worst_wavelength_nm",
    "max_spike_score",
}

ROW_WIDE_AFFECTED_PIXEL_PCT = 80.0
SINGLE_BAND_DOMINANT_WAVELENGTH_SHARE_PCT = 80.0
MULTI_BAND_SPIKES_PER_AFFECTED_PIXEL = 1.5
LOCALIZED_AFFECTED_PIXEL_PCT = 20.0
LOCALIZED_DOMINANT_WAVELENGTH_SHARE_PCT = 50.0
SEVERE_ISOLATED_MEAN_SPIKE_SCORE = 25.0
SEVERE_ISOLATED_MAX_SPIKE_SCORE = 40.0


def _empty_row_profile():
    return pd.DataFrame(columns=[
        "Defect label",
        "Row",
        "Total spikes",
        "% affected pixels",
        "Spikes per affected pixel",
        "Dominant wavelength",
        "Dominant wavelength count",
        "Dominant wavelength share %",
        "Row consistency score",
        "Mean spike score",
        "Std spike score",
        "Score coefficient of variation",
    ])


def _row_pixel_denominators(spike_df, analysis_mask=None):
    rows = spike_df["row"].astype(int)
    if analysis_mask is not None:
        mask = np.asarray(analysis_mask).astype(bool)
        pixels_by_row = np.count_nonzero(mask, axis=1)
        return {
            int(row): int(pixels_by_row[int(row)]) if 0 <= int(row) < len(pixels_by_row) else 0
            for row in rows.unique()
        }

    if "col" in spike_df.columns and len(spike_df) > 0:
        image_width = int(spike_df["col"].max()) + 1
        return {int(row): image_width for row in rows.unique()}
    return {int(row): 0 for row in rows.unique()}


def _dominant_wavelength_by_row(spike_df):
    counts = (
        spike_df.groupby(["row", "worst_wavelength_nm"], dropna=False)
        .size()
        .reset_index(name="Dominant wavelength count")
        .sort_values(["row", "Dominant wavelength count", "worst_wavelength_nm"], ascending=[True, False, True])
    )
    dominant = counts.drop_duplicates("row", keep="first").rename(
        columns={
            "row": "Row",
            "worst_wavelength_nm": "Dominant wavelength",
        }
    )
    return dominant


def _classify_row_defect(row):
    affected_pct = float(row["% affected pixels"])
    dominant_share = float(row["Dominant wavelength share %"])
    spikes_per_pixel = float(row["Spikes per affected pixel"])
    mean_score = float(row["Mean spike score"])
    max_score = float(row.get("_max_spike_score", np.nan))

    if (
        affected_pct > ROW_WIDE_AFFECTED_PIXEL_PCT
        and dominant_share > SINGLE_BAND_DOMINANT_WAVELENGTH_SHARE_PCT
    ):
        return "Row-wide single-band defect"
    if (
        affected_pct > ROW_WIDE_AFFECTED_PIXEL_PCT
        and spikes_per_pixel > MULTI_BAND_SPIKES_PER_AFFECTED_PIXEL
    ):
        return "Row-wide multi-band defect"
    if (
        affected_pct < LOCALIZED_AFFECTED_PIXEL_PCT
        and (
            mean_score > SEVERE_ISOLATED_MEAN_SPIKE_SCORE
            or max_score > SEVERE_ISOLATED_MAX_SPIKE_SCORE
        )
    ):
        return "Severe isolated defects"
    if (
        affected_pct < LOCALIZED_AFFECTED_PIXEL_PCT
        and dominant_share < LOCALIZED_DOMINANT_WAVELENGTH_SHARE_PCT
    ):
        return "Localized random noise"
    return "Mixed / uncertain"


def build_row_defect_profile(spike_df, *, analysis_mask=None):
    """Summarize row-wise structure in detected spike records."""

    if spike_df is None or len(spike_df) == 0:
        return _empty_row_profile()
    missing = REQUIRED_STRUCTURED_SPIKE_COLUMNS.difference(spike_df.columns)
    if missing:
        raise ValueError(f"Spike records are missing required columns: {', '.join(sorted(missing))}")

    working = spike_df.copy()
    working["row"] = working["row"].astype(int)
    working["col"] = working["col"].astype(int)
    working["worst_wavelength_nm"] = working["worst_wavelength_nm"].astype(float)
    working["max_spike_score"] = working["max_spike_score"].astype(float)

    row_pixels = _row_pixel_denominators(working, analysis_mask=analysis_mask)
    row_summary = (
        working.groupby("row")
        .agg(
            **{
                "Total spikes": ("row", "size"),
                "_unique_affected_pixels": ("col", "nunique"),
                "Mean spike score": ("max_spike_score", "mean"),
                "Std spike score": ("max_spike_score", "std"),
                "_max_spike_score": ("max_spike_score", "max"),
            }
        )
        .reset_index()
        .rename(columns={"row": "Row"})
    )
    row_summary["Std spike score"] = row_summary["Std spike score"].fillna(0.0)
    row_summary["_pixels_in_row"] = row_summary["Row"].map(lambda row: row_pixels.get(int(row), 0)).astype(float)
    row_summary["% affected pixels"] = np.where(
        row_summary["_pixels_in_row"] > 0,
        100.0 * row_summary["_unique_affected_pixels"].astype(float) / row_summary["_pixels_in_row"],
        0.0,
    )
    row_summary["Spikes per affected pixel"] = np.where(
        row_summary["_unique_affected_pixels"].astype(float) > 0,
        row_summary["Total spikes"].astype(float) / row_summary["_unique_affected_pixels"].astype(float),
        0.0,
    )

    dominant = _dominant_wavelength_by_row(working)
    profile = row_summary.merge(dominant, on="Row", how="left")
    profile["Dominant wavelength share %"] = np.where(
        profile["Total spikes"].astype(float) > 0,
        100.0 * profile["Dominant wavelength count"].astype(float) / profile["Total spikes"].astype(float),
        0.0,
    )
    profile["Row consistency score"] = np.where(
        profile["_unique_affected_pixels"].astype(float) > 0,
        profile["Dominant wavelength count"].astype(float) / profile["_unique_affected_pixels"].astype(float),
        0.0,
    )
    profile["Score coefficient of variation"] = np.where(
        profile["Mean spike score"].abs() > 0,
        profile["Std spike score"].astype(float) / profile["Mean spike score"].abs(),
        0.0,
    )
    profile["Defect label"] = profile.apply(_classify_row_defect, axis=1)

    columns = [
        "Defect label",
        "Row",
        "Total spikes",
        "% affected pixels",
        "Spikes per affected pixel",
        "Dominant wavelength",
        "Dominant wavelength count",
        "Dominant wavelength share %",
        "Row consistency score",
        "Mean spike score",
        "Std spike score",
        "Score coefficient of variation",
    ]
    return (
        profile.sort_values(["Total spikes", "Row"], ascending=[False, True])
        .reset_index(drop=True)[columns]
    )


def build_spikes_by_row(spike_df, *, analysis_mask=None):
    if spike_df is None or len(spike_df) == 0:
        return pd.DataFrame(columns=[
            "row",
            "total_spikes",
            "unique_affected_pixels",
            "percent_affected_pixels",
            "mean_spike_score",
            "max_spike_score",
        ])
    working = spike_df.copy()
    working["row"] = working["row"].astype(int)
    working["col"] = working["col"].astype(int)
    row_pixels = _row_pixel_denominators(working, analysis_mask=analysis_mask)
    summary = (
        working.groupby("row")
        .agg(
            total_spikes=("row", "size"),
            unique_affected_pixels=("col", "nunique"),
            mean_spike_score=("max_spike_score", "mean"),
            max_spike_score=("max_spike_score", "max"),
        )
        .reset_index()
        .sort_values(["total_spikes", "row"], ascending=[False, True])
        .reset_index(drop=True)
    )
    pixels = summary["row"].map(lambda row: row_pixels.get(int(row), 0)).astype(float)
    summary["percent_affected_pixels"] = np.where(
        pixels > 0,
        100.0 * summary["unique_affected_pixels"].astype(float) / pixels,
        0.0,
    )
    return summary


def build_spikes_by_wavelength(spike_df):
    if spike_df is None or len(spike_df) == 0:
        return pd.DataFrame(columns=[
            "band_index",
            "wavelength_nm",
            "total_spikes",
            "mean_spike_score",
            "max_spike_score",
        ])
    return (
        spike_df.groupby(["worst_band_index", "worst_wavelength_nm"])
        .agg(
            total_spikes=("worst_band_index", "size"),
            mean_spike_score=("max_spike_score", "mean"),
            max_spike_score=("max_spike_score", "max"),
        )
        .reset_index()
        .rename(columns={
            "worst_band_index": "band_index",
            "worst_wavelength_nm": "wavelength_nm",
        })
        .sort_values(["total_spikes", "band_index"], ascending=[False, True])
        .reset_index(drop=True)
    )


def build_row_wavelength_matrix(spike_df, *, value="count", top_rows=None, top_wavelengths=None):
    if spike_df is None or len(spike_df) == 0:
        return pd.DataFrame()

    working = spike_df.copy()
    working["row"] = working["row"].astype(int)
    working["worst_wavelength_nm"] = working["worst_wavelength_nm"].astype(float)
    row_counts = working.groupby("row").size().sort_values(ascending=False)
    wavelength_counts = working.groupby("worst_wavelength_nm").size().sort_values(ascending=False)
    selected_rows = row_counts.index.tolist()
    selected_wavelengths = wavelength_counts.index.tolist()
    if top_rows is not None:
        selected_rows = selected_rows[:max(1, int(top_rows))]
    if top_wavelengths is not None:
        selected_wavelengths = selected_wavelengths[:max(1, int(top_wavelengths))]
    selected_rows = sorted(int(row) for row in selected_rows)
    selected_wavelengths = sorted(float(wavelength) for wavelength in selected_wavelengths)

    filtered = working[
        working["row"].isin(selected_rows)
        & working["worst_wavelength_nm"].isin(selected_wavelengths)
    ].copy()
    aggfunc = "mean" if value == "mean_score" else "size"
    values = "max_spike_score" if value == "mean_score" else None
    matrix = pd.pivot_table(
        filtered,
        index="row",
        columns="worst_wavelength_nm",
        values=values,
        aggfunc=aggfunc,
        fill_value=0,
    )
    matrix = matrix.reindex(index=selected_rows, columns=selected_wavelengths, fill_value=0)
    matrix.index.name = "Row"
    matrix.columns.name = "Wavelength nm"
    return matrix


def build_structured_spike_export_tables(spike_df, *, analysis_mask=None):
    return {
        "spikes_by_row": build_spikes_by_row(spike_df, analysis_mask=analysis_mask),
        "spikes_by_wavelength": build_spikes_by_wavelength(spike_df),
        "row_wavelength_matrix": build_row_wavelength_matrix(spike_df).reset_index(),
        "row_defect_profile": build_row_defect_profile(spike_df, analysis_mask=analysis_mask),
    }

