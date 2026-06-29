"""Interactive spike inspection widgets."""

from __future__ import annotations

import base64
import html
import io
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from IPython.display import HTML, clear_output, display

from preprocess.despike_diagnostics import build_row_defect_profile, build_row_wavelength_matrix
from preprocess.despike_statistics_workbook import (
    add_statistics_sheet_to_workbook_bytes,
    build_statistics_summary_context,
)
from preprocess.wavelength_exclusions import shade_excluded_wavelength_ranges
from visualization.despike import (
    _format_metric,
    _spike_correction_count,
    _spike_overlay_cmap,
    _spike_status_html,
    make_spike_map,
    plot_ordered_row_wavelength_heatmap_figure,
    plot_row_defect_severity_figure,
    plot_rows_vs_dominant_wavelength_figure,
)


REQUIRED_SPIKE_DIAGNOSTIC_COLUMNS = {
    "row",
    "col",
    "worst_band_index",
    "worst_wavelength_nm",
    "max_spike_score",
}

_XLSX_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>"""

_XLSX_ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""

_XLSX_STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="1"><font><sz val="11"/><color theme="1"/><name val="Calibri"/><family val="2"/></font></fonts>
<fills count="1"><fill><patternFill patternType="none"/></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


def _table_html(df, *, max_height="360px"):
    """Plain table with Excel-matching header colors. Used for the row defect profile."""
    table = df.to_html(index=False, escape=True, border=0, classes="spike-diagnostic-table")
    return widgets.HTML(
        "<style>"
        ".spike-diagnostic-table{border-collapse:collapse;width:100%;font-size:12px;color:#172033;}"
        ".spike-diagnostic-table th{position:sticky;top:0;background:#3B7DD8;color:white;font-weight:700;"
        "border-bottom:2px solid #2E4A8C;padding:6px 8px;text-align:center;z-index:1;}"
        ".spike-diagnostic-table td{border-bottom:1px solid #e5eaf0;padding:5px 8px;text-align:center;}"
        ".spike-diagnostic-table tr:nth-child(even) td{background:#F5F5F5;}"
        "</style>"
        f"<div style='max-height:{max_height};overflow:auto;border:1px solid #d7dee8;border-radius:8px;'>"
        f"{table}</div>"
    )


# Per-category colors matching the Excel report exactly
_DIAG_CATEGORY_COLORS = [
    ("#C0392B", "#FADBD8"),  # ROW-WIDE SINGLE-BAND DEFECT  — red
    ("#D35400", "#FDEBD0"),  # SEVERE ISOLATED DEFECTS       — orange
    ("#6C3483", "#E8DAEF"),  # ROW-WIDE MULTI-BAND DEFECT    — purple
    ("#1E8449", "#D5F5E3"),  # LOCALIZED RANDOM NOISE        — green
    ("#0E7C7B", "#D0ECE7"),  # MIXED / UNCERTAIN             — teal
]


def _diag_table_html(diag_rows):
    """Render the structured artifact diagnosis table with per-category color coding matching the Excel."""
    header = (
        "<tr style='background:#3B7DD8;'>"
        "<td style='padding:6px 10px;width:24%;color:white;font-weight:700;font-size:12px;'>Category</td>"
        "<td style='padding:6px 10px;width:36%;color:white;font-weight:700;font-size:12px;'>Detection rule</td>"
        "<td style='padding:6px 10px;width:20%;color:white;font-weight:700;font-size:12px;text-align:center;'>Summary</td>"
        "<td style='padding:6px 10px;width:20%;color:white;font-weight:700;font-size:12px;'>Notes</td>"
        "</tr>"
    )
    rows_html = []
    border = "border-bottom:1px solid #e5eaf0;"
    for i, (category, rule, summary, notes) in enumerate(diag_rows):
        fg, bg = _DIAG_CATEGORY_COLORS[i % len(_DIAG_CATEGORY_COLORS)]
        rows_html.append(
            f"<tr>"
            f"<td style='padding:7px 10px;background:{bg};color:{fg};font-weight:700;"
            f"font-size:11px;{border}'>{html.escape(str(category))}</td>"
            f"<td style='padding:7px 10px;background:#F5F5F5;color:#374151;font-style:italic;"
            f"font-size:11px;{border}'>{html.escape(str(rule))}</td>"
            f"<td style='padding:7px 10px;background:{bg};color:{fg};font-weight:700;font-size:11px;"
            f"text-align:center;{border}'>{html.escape(str(summary))}</td>"
            f"<td style='padding:7px 10px;background:#F5F5F5;color:#374151;font-size:11px;"
            f"{border}'>{html.escape(str(notes))}</td>"
            f"</tr>"
        )
    table_html = (
        "<table style='border-collapse:collapse;width:100%;'>"
        + header
        + "".join(rows_html)
        + "</table>"
    )
    return widgets.HTML(
        "<div style='border:1px solid #d7dee8;border-radius:8px;overflow:hidden;'>"
        + table_html
        + "</div>"
    )


def _build_display_row_df(row_summary, row_defect_profile=None):
    """Build a display-ready row summary with Excel-matching column names and subset.

    Mirrors the 'ALL AFFECTED ROWS' table in the Statistics sheet:
    Row (y) | Total Spikes | % Affected Px | Mean Score | Max Score |
    Dom. Wavelength | Dom. Share % | Row Consistency | Defect
    """
    want = ["row_index_y", "spike_count", "percent_affected_pixels",
            "mean_spike_score", "max_spike_score", "top_1_affected_wavelength"]
    df = row_summary[[c for c in want if c in row_summary.columns]].copy()
    df = df.rename(columns={
        "row_index_y": "Row (y)",
        "spike_count": "Total Spikes",
        "percent_affected_pixels": "% Affected Px",
        "mean_spike_score": "Mean Score",
        "max_spike_score": "Max Score",
        "top_1_affected_wavelength": "Dom. Wavelength",
    })
    if row_defect_profile is not None and not row_defect_profile.empty:
        try:
            dp = row_defect_profile.set_index("Row")
            row_idx = row_summary["row_index_y"].astype(int)
            if "Dominant wavelength share %" in dp.columns:
                df["Dom. Share %"] = row_idx.map(
                    lambda r: dp.loc[r, "Dominant wavelength share %"] if r in dp.index else np.nan
                ).values
            if "Row consistency score" in dp.columns:
                df["Row Consistency"] = row_idx.map(
                    lambda r: dp.loc[r, "Row consistency score"] if r in dp.index else np.nan
                ).values
            if "Defect label" in dp.columns:
                df["Defect"] = row_idx.map(
                    lambda r: str(dp.loc[r, "Defect label"]) if r in dp.index else ""
                ).values
        except Exception:
            pass
    return df


def _build_display_wave_df(wavelength_summary):
    """Build a display-ready wavelength summary with Excel-matching column names.

    Mirrors the 'ALL AFFECTED WAVELENGTHS' table in the Statistics sheet:
    Wavelength (nm) | Band | Total Spikes | % of Total | Mean Score | Max Score
    """
    df = wavelength_summary.copy()
    df = df.rename(columns={
        "wavelength_nm": "Wavelength (nm)",
        "band_index": "Band",
        "spike_count": "Total Spikes",
        "percentage_of_total_spikes": "% of Total",
        "mean_spike_score": "Mean Score",
        "max_spike_score": "Max Score",
    })
    col_order = ["Wavelength (nm)", "Band", "Total Spikes", "% of Total", "Mean Score", "Max Score"]
    ordered = [c for c in col_order if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra]


def _styled_table_html(df, *, max_height="360px", format_dict=None, gradient_cols=None):
    """Render a DataFrame with Excel-matching aesthetics using pandas Styler.

    gradient_cols: dict mapping column name → matplotlib cmap name.
    The gradient is computed from raw values; format_dict controls display text.
    """
    styler = df.style.hide(axis="index")

    # Alternating row stripe (applied first so gradients can override)
    styler = styler.set_properties(
        **{"background-color": "#F5F5F5"},
        subset=pd.IndexSlice[1::2, :],
    )

    # Background gradients for numeric columns (override the stripe on those cols)
    if gradient_cols:
        for col, cmap_name in gradient_cols.items():
            if col in df.columns:
                try:
                    styler = styler.background_gradient(
                        subset=[col],
                        cmap=cmap_name,
                        vmin=float(df[col].min()),
                        vmax=float(df[col].max()),
                        axis=0,
                    )
                except Exception:
                    pass

    # Display formatting (applied after gradient — does not affect gradient computation)
    if format_dict:
        styler = styler.format(
            {k: v for k, v in format_dict.items() if k in df.columns},
            na_rep="—",
        )

    styler = styler.set_table_styles([
        {"selector": "", "props": [
            ("border-collapse", "collapse"),
            ("width", "100%"),
            ("font-size", "12px"),
            ("color", "#172033"),
        ]},
        {"selector": "th", "props": [
            ("background-color", "#3B7DD8"),
            ("color", "white"),
            ("font-weight", "bold"),
            ("text-align", "center"),
            ("padding", "6px 8px"),
            ("position", "sticky"),
            ("top", "0"),
            ("z-index", "1"),
            ("border-bottom", "2px solid #2E4A8C"),
        ]},
        {"selector": "td", "props": [
            ("text-align", "center"),
            ("padding", "5px 8px"),
            ("border-bottom", "1px solid #e5eaf0"),
        ]},
    ])

    html_str = styler.to_html()
    return widgets.HTML(
        f"<div style='max-height:{max_height};overflow:auto;"
        f"border:1px solid #d7dee8;border-radius:8px;'>"
        f"{html_str}</div>"
    )


def _round_numeric_columns(df):
    rounded = df.copy()
    for column in rounded.columns:
        if pd.api.types.is_float_dtype(rounded[column]):
            rounded[column] = rounded[column].round(4)
    return rounded


def _xlsx_column_name(index):
    index = int(index) + 1
    letters = []
    while index:
        index, remainder = divmod(index - 1, 26)
        letters.append(chr(65 + remainder))
    return "".join(reversed(letters))


def _sanitize_sheet_name(name, used):
    invalid = set("[]:*?/\\")
    text = "".join("_" if char in invalid else char for char in str(name)).strip() or "Sheet"
    text = text[:31]
    candidate = text
    suffix = 1
    while candidate in used:
        marker = f"_{suffix}"
        candidate = f"{text[:31 - len(marker)]}{marker}"
        suffix += 1
    used.add(candidate)
    return candidate


def _xml_attr(value):
    return escape(str(value), {'"': "&quot;"})


def _xlsx_cell(value, row_idx, col_idx):
    ref = f"{_xlsx_column_name(col_idx)}{row_idx}"
    if value is None or pd.isna(value):
        return f'<c r="{ref}"/>'
    if isinstance(value, (np.integer, int)):
        return f'<c r="{ref}"><v>{int(value)}</v></c>'
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if np.isfinite(value):
            return f'<c r="{ref}"><v>{value:.15g}</v></c>'
        return f'<c r="{ref}"/>'
    if isinstance(value, (np.bool_, bool)):
        return f'<c r="{ref}" t="b"><v>{1 if bool(value) else 0}</v></c>'
    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def _dataframe_to_worksheet_xml(df):
    df = pd.DataFrame(df).copy()
    rows = []
    header_cells = [_xlsx_cell(column, 1, idx) for idx, column in enumerate(df.columns)]
    rows.append(f'<row r="1">{"".join(header_cells)}</row>')
    for row_number, (_, row) in enumerate(df.iterrows(), start=2):
        cells = [_xlsx_cell(value, row_number, col_idx) for col_idx, value in enumerate(row.tolist())]
        rows.append(f'<row r="{row_number}">{"".join(cells)}</row>')
    col_count = max(len(df.columns), 1)
    row_count = max(len(df) + 1, 1)
    dimension = f"A1:{_xlsx_column_name(col_count - 1)}{row_count}"
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="{dimension}"/>'
        '<sheetViews><sheetView workbookViewId="0"/></sheetViews>'
        '<sheetFormatPr defaultRowHeight="15"/>'
        f'<sheetData>{"".join(rows)}</sheetData>'
        '</worksheet>'
    )


def _xlsx_bytes_from_tables(tables):
    used_names = set()
    sheet_entries = []
    for title, df in tables:
        sheet_entries.append((_sanitize_sheet_name(title, used_names), pd.DataFrame(df)))

    workbook_sheets = []
    workbook_rels = []
    content_overrides = []
    for idx, (sheet_name, _) in enumerate(sheet_entries, start=1):
        workbook_sheets.append(
            f'<sheet name="{_xml_attr(sheet_name)}" sheetId="{idx}" r:id="rId{idx}"/>'
        )
        workbook_rels.append(
            f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>'
        )
        content_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    style_rel_id = len(sheet_entries) + 1
    workbook_rels.append(
        f'<Relationship Id="rId{style_rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    content_types = _XLSX_CONTENT_TYPES.replace(
        "</Types>",
        "".join(content_overrides) + "</Types>",
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(workbook_sheets)}</sheets>'
        '</workbook>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(workbook_rels)}'
        '</Relationships>'
    )

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", _XLSX_ROOT_RELS)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", rels)
        archive.writestr("xl/styles.xml", _XLSX_STYLES)
        for idx, (_, df) in enumerate(sheet_entries, start=1):
            archive.writestr(f"xl/worksheets/sheet{idx}.xml", _dataframe_to_worksheet_xml(df))
    return output.getvalue()


def _download_script_for_bytes(payload, filename, mime_type):
    encoded = base64.b64encode(payload).decode("ascii")
    key = f"hyperspectral-download::{filename}::{len(payload)}::{datetime.now().timestamp()}"
    return f"""
    <script>
    (function() {{
        const storageKey = {key!r};
        if (window.sessionStorage.getItem(storageKey) === "done") {{
            return;
        }}
        const a = document.createElement('a');
        a.href = "data:{mime_type};base64,{encoded}";
        a.download = {filename!r};
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.sessionStorage.setItem(storageKey, "done");
    }})();
    </script>
    """


def _spike_missing_columns_html(missing_columns):
    missing = ", ".join(sorted(missing_columns))
    return widgets.HTML(
        "<div style='padding:12px;border:1px solid #e2d7b4;border-radius:8px;background:#fff9e8;'>"
        "<b>Spike diagnostics unavailable</b><br>"
        f"<span style='color:#6b4e16;'>Detected spike records are missing: {html.escape(missing)}.</span>"
        "</div>"
    )


def summarize_spikes_by_row(spike_df, analysis_mask=None):
    total = max(len(spike_df), 1)
    summary = (
        spike_df.groupby("row")
        .agg(
            spike_count=("row", "size"),
            unique_affected_pixels=("col", "nunique"),
            max_spike_score=("max_spike_score", "max"),
            mean_spike_score=("max_spike_score", "mean"),
        )
        .reset_index()
        .rename(columns={"row": "row_index_y"})
        .sort_values(["spike_count", "row_index_y"], ascending=[False, True])
        .reset_index(drop=True)
    )
    summary["percentage_of_total_spikes"] = 100.0 * summary["spike_count"] / float(total)
    if analysis_mask is not None:
        mask = np.asarray(analysis_mask).astype(bool)
        pixels_by_row = np.count_nonzero(mask, axis=1)
        summary["pixels_in_row"] = [
            int(pixels_by_row[int(row)]) if 0 <= int(row) < len(pixels_by_row) else 0
            for row in summary["row_index_y"]
        ]
    else:
        summary["pixels_in_row"] = summary["unique_affected_pixels"].astype(int)
    summary["percent_affected_pixels"] = np.where(
        summary["pixels_in_row"].astype(float) > 0,
        100.0 * summary["unique_affected_pixels"].astype(float) / summary["pixels_in_row"].astype(float),
        0.0,
    )
    summary["spikes_per_affected_pixel"] = np.where(
        summary["unique_affected_pixels"].astype(float) > 0,
        summary["spike_count"].astype(float) / summary["unique_affected_pixels"].astype(float),
        0.0,
    )
    summary["spikes_per_total_pixel"] = np.where(
        summary["pixels_in_row"].astype(float) > 0,
        summary["spike_count"].astype(float) / summary["pixels_in_row"].astype(float),
        0.0,
    )
    if "worst_wavelength_nm" in spike_df.columns:
        wavelength_source = "worst_wavelength_nm"
    elif "worst_band_index" in spike_df.columns:
        wavelength_source = "worst_band_index"
    else:
        wavelength_source = None

    top_by_row = {}
    if wavelength_source is not None:
        grouped_counts = (
            spike_df.groupby(["row", wavelength_source])
            .size()
            .reset_index(name="top_spike_count")
            .sort_values(["row", "top_spike_count", wavelength_source], ascending=[True, False, True])
        )
        for row_value, row_counts in grouped_counts.groupby("row", sort=False):
            top_by_row[int(row_value)] = [
                (item[wavelength_source], int(item["top_spike_count"]))
                for _, item in row_counts.head(3).iterrows()
            ]

    def format_wavelength(value):
        if wavelength_source == "worst_wavelength_nm":
            try:
                return f"{float(value):g} nm"
            except Exception:
                return str(value)
        if wavelength_source == "worst_band_index":
            try:
                return f"Band {int(value)}"
            except Exception:
                return str(value)
        return ""

    for rank in range(1, 4):
        wavelength_values = []
        count_values = []
        for row_value in summary["row_index_y"].astype(int):
            items = top_by_row.get(int(row_value), [])
            if len(items) >= rank:
                wavelength, count = items[rank - 1]
                wavelength_values.append(format_wavelength(wavelength))
                count_values.append(int(count))
            else:
                wavelength_values.append("--")
                count_values.append("")
        summary[f"top_{rank}_affected_wavelength"] = wavelength_values
        summary[f"top_{rank}_spike_count"] = count_values

    columns = [
        "row_index_y",
        "spike_count",
        "percentage_of_total_spikes",
        "pixels_in_row",
        "unique_affected_pixels",
        "percent_affected_pixels",
        "spikes_per_affected_pixel",
        "spikes_per_total_pixel",
        "max_spike_score",
        "mean_spike_score",
    ]
    for rank in range(1, 4):
        columns.extend([f"top_{rank}_affected_wavelength", f"top_{rank}_spike_count"])
    return summary[columns]


def summarize_spikes_by_wavelength(spike_df):
    total = max(len(spike_df), 1)
    summary = (
        spike_df.groupby(["worst_band_index", "worst_wavelength_nm"])
        .agg(
            spike_count=("worst_band_index", "size"),
            max_spike_score=("max_spike_score", "max"),
            mean_spike_score=("max_spike_score", "mean"),
        )
        .reset_index()
        .rename(columns={
            "worst_band_index": "band_index",
            "worst_wavelength_nm": "wavelength_nm",
        })
        .sort_values(["spike_count", "band_index"], ascending=[False, True])
        .reset_index(drop=True)
    )
    summary["percentage_of_total_spikes"] = 100.0 * summary["spike_count"] / float(total)
    return summary[[
        "band_index",
        "wavelength_nm",
        "spike_count",
        "percentage_of_total_spikes",
        "max_spike_score",
        "mean_spike_score",
    ]]


def _build_row_wavelength_pivot(spike_df, *, top_rows=30, top_wavelengths=30):
    row_summary = summarize_spikes_by_row(spike_df)
    wavelength_summary = summarize_spikes_by_wavelength(spike_df)
    selected_rows = sorted(row_summary["row_index_y"].head(max(1, int(top_rows))).astype(int).tolist())
    selected_bands = sorted(wavelength_summary["band_index"].head(max(1, int(top_wavelengths))).astype(int).tolist())
    filtered = spike_df[
        spike_df["row"].astype(int).isin(selected_rows)
        & spike_df["worst_band_index"].astype(int).isin(selected_bands)
    ].copy()
    if len(filtered) == 0:
        return pd.DataFrame(index=selected_rows, columns=selected_bands).fillna(0).astype(int), wavelength_summary
    pivot = pd.pivot_table(
        filtered,
        index="row",
        columns="worst_band_index",
        values="max_spike_score",
        aggfunc="size",
        fill_value=0,
    )
    pivot = pivot.reindex(index=selected_rows, columns=selected_bands, fill_value=0).astype(int)
    return pivot, wavelength_summary


def _spike_count_heatmap_cmap():
    return LinearSegmentedColormap.from_list(
        "spike_count_gray_blue_red",
        [
            (0.00, "#e5e7eb"),
            (0.08, "#cfe8ff"),
            (0.45, "#3B7DD8"),
            (1.00, "#d62728"),
        ],
    )


def _structured_artifact_diagnosis_panel(spike_df, *, analysis_mask=None):
    row_profile = _round_numeric_columns(build_row_defect_profile(spike_df, analysis_mask=analysis_mask))
    plots_out = widgets.Output()
    state = {"figures": []}

    def close_structured_figures():
        for fig in state.get("figures", []):
            try:
                plt.close(fig)
            except Exception:
                pass
        state["figures"] = []
        with plots_out:
            clear_output(wait=True)

    def render_structured_figures():
        close_structured_figures()
        with plots_out:
            clear_output(wait=True)
            figures = [
                plot_rows_vs_dominant_wavelength_figure(spike_df, analysis_mask=analysis_mask),
                plot_row_defect_severity_figure(spike_df, analysis_mask=analysis_mask),
                plot_ordered_row_wavelength_heatmap_figure(spike_df, top_rows=40, top_wavelengths=40),
            ]
            state["figures"] = figures
            for figure in figures:
                display(figure.canvas)

    label_counts = row_profile["Defect label"].value_counts().to_dict() if "Defect label" in row_profile else {}
    label_bits = [
        f"<span style='display:inline-block;margin-right:14px;'><b>{html.escape(str(label))}</b>: {int(count):,}</span>"
        for label, count in label_counts.items()
    ]
    label_summary = "".join(label_bits) or "<span>No row labels available.</span>"
    panel = widgets.VBox(
        [
            widgets.HTML(
                "<div style='font-size:12px;color:#374151;line-height:1.5;'>"
                "This section separates row-wide single-band defects, row-wide multi-band defects, localized random noise, "
                "severe isolated defects, and mixed cases using named diagnostic thresholds. "
                "Dominant wavelength share near 90-100% indicates one specific affected wavelength; 40-70% indicates a few "
                "dominant wavelengths; below 30% indicates broad wavelength spread. Low score CV means similar intensity "
                "across pixels, while high score CV indicates mixed intensity."
                f"<div style='margin-top:8px;'>{label_summary}</div>"
                "</div>"
            ),
            widgets.HTML("<b>Row defect profile</b>"),
            _table_html(row_profile, max_height="420px"),
            widgets.HTML("<b>Structured artifact plots</b>"),
            plots_out,
        ],
        layout=widgets.Layout(gap="8px"),
    )
    panel._hyperspectral_close = close_structured_figures
    panel._hyperspectral_render = render_structured_figures
    panel._hyperspectral_has_figures = lambda: bool(state.get("figures"))
    return panel


def _statistics_summary_panel(row_summary, wavelength_summary, row_defect_profile, row_wavelength_matrix):
    try:
        ctx = build_statistics_summary_context(
            row_summary,
            wavelength_summary,
            row_defect_profile,
            row_wavelength_matrix,
        )
    except Exception as exc:
        return widgets.HTML(
            "<div style='padding:10px;border:1px solid #e2d7b4;border-radius:8px;background:#fff9e8;'>"
            "<b>Statistics summary unavailable</b><br>"
            f"{html.escape(type(exc).__name__)}: {html.escape(str(exc))}"
            "</div>"
        )

    def card(label, value, note="", color="#1A2744", bg="#EEF3FC"):
        return (
            f"<div style='border:1px solid #d0d0d0;background:{bg};min-width:130px;flex:1;'>"
            f"<div style='background:{color};color:white;font-size:11px;font-weight:700;text-align:center;padding:5px;'>"
            f"{html.escape(str(label))}</div>"
            f"<div style='font-size:18px;font-weight:700;color:{color};text-align:center;padding:10px 6px;'>"
            f"{html.escape(str(value))}</div>"
            f"<div style='font-size:10px;color:#6b7280;text-align:center;padding:0 4px 6px;'>{html.escape(str(note))}</div>"
            "</div>"
        )

    total_spikes = ctx["total_spikes"]
    sb_rows = ctx["sb_rows"]
    si_rows = ctx["si_rows"]
    mb_rows = ctx["mb_rows"]
    rn_rows = ctx["rn_rows"]
    mx_rows = ctx["mx_rows"]
    sb_spikes = ctx["sb_spikes"]
    si_spikes = ctx["si_spikes"]
    diag_rows = [
        (
            "ROW-WIDE SINGLE-BAND DEFECT",
            "% affected > 80% AND dominant wavelength share > 80%",
            f"{len(sb_rows)} rows  ({100 * sb_spikes / total_spikes:.1f}% of spikes)",
            ", ".join(str(int(row)) for row in sb_rows["Row"].tolist()),
        ),
        (
            "SEVERE ISOLATED DEFECTS",
            "% affected < 20% AND (mean score > 25 OR max score > 40)",
            f"{len(si_rows)} rows  ({100 * si_spikes / total_spikes:.1f}% of spikes)",
            "Low spatial extent - see row table for details",
        ),
        (
            "ROW-WIDE MULTI-BAND DEFECT",
            "% affected > 80% AND spikes per affected pixel > 1.5",
            f"{len(mb_rows)} rows",
            "None detected" if len(mb_rows) == 0 else ", ".join(str(int(row)) for row in mb_rows["Row"]),
        ),
        (
            "LOCALIZED RANDOM NOISE",
            "% affected < 20% AND dominant wavelength share < 50%",
            f"{len(rn_rows)} rows",
            "None detected" if len(rn_rows) == 0 else f"{len(rn_rows)} rows - see Row defect profile sheet",
        ),
        (
            "MIXED / UNCERTAIN",
            "Does not cleanly fit any category above",
            f"{len(mx_rows)} rows",
            "None detected" if len(mx_rows) == 0 else ", ".join(str(int(row)) for row in mx_rows["Row"]),
        ),
    ]
    cards_1 = "".join([
        card("TOTAL SPIKES", f"{ctx['total_spikes']:,}"),
        card("AFFECTED ROWS", ctx["total_rows"]),
        card("AFFECTED WAVELENGTHS", ctx["total_wavelengths"]),
        card("FULLY CORRUPTED ROWS", ctx["rows_100pct"], "100% pixels affected", "#C0392B", "#FADBD8"),
        card("NEAR-CLEAN ROWS", ctx["rows_lt5pct"], "<5% pixels affected", "#1E8449", "#D5F5E3"),
    ])
    cards_2 = "".join([
        card("WORST ROW (SPIKES)", ctx["worst_row_spikes"], "", "#C0392B", "#FADBD8"),
        card("WORST ROW (% AFFECTED)", ctx["worst_row_pct"], "", "#D35400", "#FDEBD0"),
        card("WORST WAVELENGTH", f"{ctx['worst_wave_nm']:.3f} nm", "", "#2E4A8C", "#C8D9F5"),
        card("MEAN SPIKE SCORE", f"{ctx['mean_score']:.2f}", "across all rows", "#0E7C7B", "#D0ECE7"),
        card("MAX SPIKE SCORE", f"{ctx['max_score']:.2f}", f"Row {ctx['max_score_row']}", "#6C3483", "#E8DAEF"),
    ])
    cards_3 = "".join([
        card("SINGLE-BAND DEFECT ROWS", len(sb_rows), f"{100 * sb_spikes / total_spikes:.1f}% of all spikes", "#C0392B", "#FADBD8"),
        card("SEVERE ISOLATED ROWS", len(si_rows), f"{100 * si_spikes / total_spikes:.1f}% of all spikes", "#D35400", "#FDEBD0"),
        card("MULTI-BAND DEFECT ROWS", len(mb_rows), "if any", "#6C3483", "#E8DAEF"),
        card("TOP-18 WAVELENGTH SHARE", f"{ctx['top18_share']:.1f}%", "of total spikes", "#2E4A8C", "#C8D9F5"),
        card("MIXED / UNCERTAIN ROWS", len(mx_rows), "see defect profile", "#0E7C7B", "#D0ECE7"),
    ])
    return widgets.VBox(
        [
            widgets.HTML(
                "<div style='background:#1A2744;color:white;padding:10px 12px;font-weight:700;font-size:15px;'>"
                "HYPERSPECTRAL SPIKE DIAGNOSTIC - STATISTICS SUMMARY"
                "</div>"
                "<div style='background:#1A2744;color:#AABBCC;padding:0 12px 10px;font-style:italic;font-size:12px;'>"
                f"{ctx['total_rows']} affected rows - {ctx['total_wavelengths']} affected wavelengths - "
                f"{ctx['total_spikes']:,} total spikes detected"
                "</div>"
            ),
            widgets.HTML("<div style='font-weight:700;color:#2E4A8C;margin-top:6px;'>OVERVIEW METRICS</div>"),
            widgets.HTML(f"<div style='display:flex;gap:8px;flex-flow:row wrap;'>{cards_1}</div>"),
            widgets.HTML(f"<div style='display:flex;gap:8px;flex-flow:row wrap;'>{cards_2}</div>"),
            widgets.HTML(f"<div style='display:flex;gap:8px;flex-flow:row wrap;'>{cards_3}</div>"),
            widgets.HTML("<div style='font-weight:700;color:#2E4A8C;margin-top:8px;'>STRUCTURED ARTIFACT DIAGNOSIS</div>"),
            _diag_table_html(diag_rows),
        ],
        layout=widgets.Layout(gap="8px"),
    )


def build_spike_diagnostics_tables(spike_df, *, analysis_mask=None, title="Spike concentration diagnostics"):
    if spike_df is None or len(spike_df) == 0:
        return widgets.HTML(
            "<div style='padding:12px;border:1px solid #d7dee8;border-radius:8px;background:#fff;'>"
            f"<b>{html.escape(title)}</b><br>"
            "<span style='color:#4b5563;'>No detected spikes are available for row/wavelength diagnostics.</span>"
            "</div>"
        )

    missing = REQUIRED_SPIKE_DIAGNOSTIC_COLUMNS.difference(spike_df.columns)
    if missing:
        return _spike_missing_columns_html(missing)

    row_summary = _round_numeric_columns(summarize_spikes_by_row(spike_df, analysis_mask=analysis_mask))
    wavelength_summary = _round_numeric_columns(summarize_spikes_by_wavelength(spike_df))
    row_defect_profile = _round_numeric_columns(build_row_defect_profile(spike_df, analysis_mask=analysis_mask))
    row_wavelength_matrix = build_row_wavelength_matrix(spike_df).reset_index()
    row_count = len(row_summary)
    wavelength_count = len(wavelength_summary)
    download_all_btn = widgets.Button(
        description="Download all tables",
        icon="download",
        tooltip="Download despiking diagnostics tables as one Excel workbook",
        layout=widgets.Layout(width="190px"),
    )
    download_feedback = widgets.Output()

    def download_all_tables(_=None):
        try:
            workbook_bytes = _xlsx_bytes_from_tables([
                ("Spikes by image row", row_summary),
                ("Spikes by wavelength", wavelength_summary),
                ("Row defect profile", row_defect_profile),
                ("Row wavelength matrix", row_wavelength_matrix),
            ])
            workbook_bytes = add_statistics_sheet_to_workbook_bytes(workbook_bytes)
            filename = f"despike_diagnostic_tables_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            script = _download_script_for_bytes(
                workbook_bytes,
                filename,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            with download_feedback:
                clear_output(wait=True)
                display(HTML(script))
                display(widgets.HTML(
                    "<span style='font-size:12px;color:#374151;'>"
                    f"Prepared <b>{html.escape(filename)}</b> with Statistics plus 4 data sheets."
                    "</span>"
                ))
        except Exception as exc:
            with download_feedback:
                clear_output(wait=True)
                display(widgets.HTML(
                    "<span style='font-size:12px;color:#991b1b;'>"
                    f"Table download failed: {html.escape(type(exc).__name__)}: {html.escape(str(exc))}"
                    "</span>"
                ))

    download_all_btn.on_click(download_all_tables)

    row_table = widgets.VBox(
        [
            widgets.HTML(
                "<div style='font-size:12px;color:#4b5563;margin-bottom:6px;'>"
                f"{row_count:,} image rows contain detected spikes. Sorted by spike count."
                "</div>"
            ),
            _styled_table_html(
                _build_display_row_df(row_summary, row_defect_profile),
                format_dict={
                    "% Affected Px": "{:.1f}%",
                    "Mean Score": "{:.4f}",
                    "Max Score": "{:.4f}",
                    "Dom. Share %": "{:.1f}%",
                    "Row Consistency": "{:.4f}",
                },
                gradient_cols={
                    "Total Spikes": "Blues",
                    "% Affected Px": "YlOrRd",
                    "Mean Score": "Reds",
                    "Max Score": "Purples",
                },
            ),
        ],
        layout=widgets.Layout(gap="4px"),
    )
    wavelength_table = widgets.VBox(
        [
            widgets.HTML(
                "<div style='font-size:12px;color:#4b5563;margin-bottom:6px;'>"
                f"{wavelength_count:,} wavelengths/bands contain detected spikes. Sorted by spike count."
                "</div>"
            ),
            _styled_table_html(
                _build_display_wave_df(wavelength_summary),
                format_dict={
                    "Wavelength (nm)": "{:.3f}",
                    "% of Total": "{:.1f}%",
                    "Mean Score": "{:.4f}",
                    "Max Score": "{:.4f}",
                },
                gradient_cols={
                    "Total Spikes": "Blues",
                    "% of Total": "YlOrRd",
                    "Mean Score": "Reds",
                    "Max Score": "Purples",
                },
            ),
        ],
        layout=widgets.Layout(gap="4px"),
    )

    row_limit = widgets.IntSlider(
        value=min(30, max(row_count, 1)),
        min=1,
        max=max(row_count, 1),
        step=1,
        description="Rows:",
        layout=widgets.Layout(width="260px"),
        style={"description_width": "48px"},
    )
    wavelength_limit = widgets.IntSlider(
        value=min(30, max(wavelength_count, 1)),
        min=1,
        max=max(wavelength_count, 1),
        step=1,
        description="Bands:",
        layout=widgets.Layout(width="260px"),
        style={"description_width": "48px"},
    )
    heatmap_out = widgets.Output()
    state = {"fig": None}

    def close_heatmap():
        fig = state.get("fig")
        if fig is not None:
            try:
                plt.close(fig)
            except Exception:
                pass
            state["fig"] = None
        with heatmap_out:
            clear_output(wait=True)

    def render_heatmap(*_args):
        pivot, current_wavelength_summary = _build_row_wavelength_pivot(
            spike_df,
            top_rows=row_limit.value,
            top_wavelengths=wavelength_limit.value,
        )
        with heatmap_out:
            close_heatmap()
            clear_output(wait=True)
            with plt.ioff():
                fig, ax = plt.subplots(figsize=(11.5, 6.0))
            state["fig"] = fig
            matrix = pivot.to_numpy(dtype=float)
            im = ax.imshow(
                matrix,
                aspect="auto",
                interpolation="nearest",
                cmap=_spike_count_heatmap_cmap(),
                vmin=0,
                vmax=max(float(np.nanmax(matrix)), 1.0),
            )
            ax.set_title("Spike count by image row and wavelength")
            ax.set_xlabel("Band / wavelength")
            ax.set_ylabel("Row index / y-coordinate")
            ax.set_yticks(np.arange(len(pivot.index)))
            ax.set_yticklabels([str(int(value)) for value in pivot.index])
            band_to_wavelength = dict(zip(
                current_wavelength_summary["band_index"].astype(int),
                current_wavelength_summary["wavelength_nm"].astype(float),
            ))
            x_labels = [
                f"{int(band)}\n{band_to_wavelength.get(int(band), np.nan):g} nm"
                for band in pivot.columns
            ]
            if len(x_labels) > 18:
                step = max(1, int(np.ceil(len(x_labels) / 18)))
                tick_positions = np.arange(0, len(x_labels), step, dtype=int)
            else:
                tick_positions = np.arange(len(x_labels), dtype=int)
            ax.set_xticks(tick_positions)
            ax.set_xticklabels([x_labels[idx] for idx in tick_positions], rotation=35, ha="right")
            cbar = fig.colorbar(im, ax=ax, shrink=0.82)
            cbar.set_label("Spike count")
            fig.tight_layout()
            display(fig.canvas)

    row_limit.observe(lambda change: render_heatmap() if change["name"] == "value" else None, names="value")
    wavelength_limit.observe(lambda change: render_heatmap() if change["name"] == "value" else None, names="value")
    heatmap_panel = widgets.VBox(
        [
            widgets.HTML(
                "<div style='font-size:12px;color:#4b5563;'>"
                "Heatmap uses only rows and bands with spikes, ranked by spike count. Increase limits to inspect more cells."
                "</div>"
            ),
            widgets.HBox([row_limit, wavelength_limit], layout=widgets.Layout(gap="10px", flex_flow="row wrap")),
            heatmap_out,
        ],
        layout=widgets.Layout(gap="8px"),
    )

    statistics_panel = _statistics_summary_panel(
        row_summary,
        wavelength_summary,
        row_defect_profile,
        row_wavelength_matrix,
    )
    structured_panel = _structured_artifact_diagnosis_panel(spike_df, analysis_mask=analysis_mask)

    accordion = widgets.Accordion(children=[statistics_panel, row_table, wavelength_table, heatmap_panel, structured_panel])
    accordion.set_title(0, "Statistics summary")
    accordion.set_title(1, "Spikes by image row")
    accordion.set_title(2, "Spikes by wavelength")
    accordion.set_title(3, "Row x wavelength heatmap")
    accordion.set_title(4, "Structured spike artifact diagnosis")
    accordion.selected_index = 0

    def render_selected_panel(change):
        if change.get("name") != "selected_index":
            return
        if change.get("new") == 3 and state.get("fig") is None:
            render_heatmap()
        if change.get("new") == 4:
            has_figures = getattr(structured_panel, "_hyperspectral_has_figures", lambda: False)
            render_structured = getattr(structured_panel, "_hyperspectral_render", None)
            if callable(render_structured) and not has_figures():
                render_structured()

    accordion.observe(render_selected_panel, names="selected_index")

    def close_all():
        close_heatmap()
        close_structured = getattr(structured_panel, "_hyperspectral_close", None)
        if callable(close_structured):
            close_structured()

    widget = widgets.VBox(
        [
            widgets.HTML(
                "<div style='padding:12px 14px;border:1px solid #d7dee8;border-radius:8px;background:#fff;'>"
                f"<div style='font-size:18px;font-weight:700;color:#111827;'>{html.escape(title)}</div>"
                "<div style='font-size:12px;color:#374151;margin-top:3px;'>"
                "Tables and heatmap reuse detected spike row, column, band, wavelength, and score records."
                "</div>"
                "</div>"
            ),
            widgets.HBox(
                [download_all_btn, download_feedback],
                layout=widgets.Layout(gap="10px", align_items="center", flex_flow="row wrap"),
            ),
            accordion,
        ],
        layout=widgets.Layout(gap="8px", padding="0"),
    )
    widget._hyperspectral_close = close_all
    widget._hyperspectral_disposable = True
    return widget


def build_lazy_spike_diagnostics_tables(spike_df, *, analysis_mask=None, title="Spike concentration diagnostics"):
    if spike_df is None or len(spike_df) == 0:
        return build_spike_diagnostics_tables(spike_df, analysis_mask=analysis_mask, title=title)

    missing = REQUIRED_SPIKE_DIAGNOSTIC_COLUMNS.difference(spike_df.columns)
    if missing:
        return _spike_missing_columns_html(missing)

    build_btn = widgets.Button(
        description="Build diagnostics",
        icon="bar-chart-2",
        tooltip="Compute despiking tables, structured diagnostics, plots, and download workbook when needed.",
        layout=widgets.Layout(width="170px"),
    )
    status_html = widgets.HTML(
        "<span style='font-size:12px;color:#4b5563;'>Diagnostics are built only when this section is opened.</span>"
    )
    body_out = widgets.Output()
    state = {"widget": None}

    def close_current():
        current = state.get("widget")
        close = getattr(current, "_hyperspectral_close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        state["widget"] = None
        with body_out:
            clear_output(wait=True)

    def build_once(_=None):
        if state.get("widget") is not None:
            return
        build_btn.disabled = True
        status_html.value = "<span style='font-size:12px;color:#4b5563;'>Building despiking diagnostics...</span>"
        with body_out:
            clear_output(wait=True)
            display(widgets.HTML("<span style='font-size:12px;color:#4b5563;'>Building diagnostics...</span>"))
        try:
            widget = build_spike_diagnostics_tables(spike_df, analysis_mask=analysis_mask, title=title)
            state["widget"] = widget
            with body_out:
                clear_output(wait=True)
                display(widget)
            status_html.value = "<span style='font-size:12px;color:#166534;'>Diagnostics ready.</span>"
        except Exception as exc:
            build_btn.disabled = False
            status_html.value = (
                "<span style='font-size:12px;color:#991b1b;'>"
                f"Diagnostics failed: {html.escape(type(exc).__name__)}: {html.escape(str(exc))}"
                "</span>"
            )
            with body_out:
                clear_output(wait=True)

    build_btn.on_click(build_once)

    panel = widgets.VBox(
        [
            widgets.HTML(
                "<div style='font-size:12px;color:#374151;line-height:1.45;'>"
                "Open this section to compute row defect tables, structured artifact plots, heatmaps, and Excel exports."
                "</div>"
            ),
            widgets.HBox([build_btn, status_html], layout=widgets.Layout(gap="10px", align_items="center", flex_flow="row wrap")),
            body_out,
        ],
        layout=widgets.Layout(gap="8px"),
    )
    accordion = widgets.Accordion(children=[panel])
    accordion.set_title(0, "Structured spike artifact diagnosis")
    accordion.selected_index = None

    def on_open(change):
        if change.get("name") == "selected_index" and change.get("new") == 0:
            build_once()

    accordion.observe(on_open, names="selected_index")
    accordion._hyperspectral_close = close_current
    accordion._hyperspectral_disposable = True
    return accordion


def render_spike_stats_html(stats):
    if stats["n_spikes"] == 0:
        return (
            "<div style='padding:10px 12px;border:1px solid #d7dee8;border-radius:8px;background:#fff;'>"
            "<b>Spike status</b><br>"
            "<span style='color:#4b5563;'>No spikes detected for the current threshold.</span>"
            "</div>"
        )
    return (
        "<div style='padding:10px 12px;border:1px solid #d7dee8;border-radius:8px;background:#fff;'>"
        "<b>Spike status</b><br>"
        f"{_spike_status_html(stats['n_spikes'])}"
        "<span style='display:inline-block;min-width:130px;padding-right:14px;'>"
        "<span style='display:block;font-size:11px;color:#4b5563;'>Strongest score</span>"
        f"<b style='font-size:15px;color:#3B7DD8;'>{stats['strongest_score']:.2f}</b>"
        "</span>"
        "<span style='display:inline-block;min-width:130px;padding-right:14px;'>"
        "<span style='display:block;font-size:11px;color:#4b5563;'>Median score</span>"
        f"<b style='font-size:15px;color:#3B7DD8;'>{stats['median_score']:.2f}</b>"
        "</span>"
        "</div>"
    )


def build_spike_viewer(
    cube_original,
    cube_corrected,
    waves,
    false_rgb,
    analysis_mask,
    spike_df,
    correction_df=None,
    half_window=5,
    metadata=None,
):
    if spike_df is None or len(spike_df) == 0:
        return widgets.HTML(
            "<div style='padding:12px;border:1px solid #d7dee8;border-radius:8px;background:#fff;'>"
            "<b>Spike inspection</b><br>"
            "<span style='color:#4b5563;'>No spikes detected for the current threshold.</span>"
            "</div>"
        )

    order_toggle = widgets.ToggleButtons(
        options=[("By severity", "severity"), ("By pixel order", "pixel")],
        value="severity",
        description="Order:",
        layout=widgets.Layout(width="320px"),
        style={"description_width": "58px"},
    )
    idx_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=max(len(spike_df) - 1, 0),
        step=1,
        description="Spike:",
        layout=widgets.Layout(width="100%"),
        style={"description_width": "58px"},
    )
    prev_btn = widgets.Button(description="Previous", layout=widgets.Layout(width="120px"))
    next_btn = widgets.Button(description="Next", layout=widgets.Layout(width="120px"))
    show_mask_chk = widgets.Checkbox(value=True, description="Show mask", indent=False)
    metadata = metadata or {}
    excluded_wavelength_ranges = (
        (metadata.get("wavelength_exclusion_metadata") or {}).get("excluded_wavelength_ranges")
        or []
    )
    threshold = (metadata.get("parameters") or {}).get("threshold")
    header_html = widgets.HTML(
        "<div style='padding:12px 14px;border:1px solid #d7dee8;border-radius:8px;background:#fff;'>"
        "<div style='font-size:18px;font-weight:700;color:#111827;'>Spike inspection</div>"
        "<div style='font-size:12px;color:#374151;margin-top:3px;'>"
        "Inspect detected spikes, compare original and corrected spectra, and confirm which records were modified."
        "</div>"
        f"<div style='margin-top:10px;'>{_spike_status_html(len(spike_df), _spike_correction_count(correction_df), threshold)}</div>"
        "</div>"
    )
    info_html = widgets.HTML()
    caption_html = widgets.HTML(
        "<div style='font-size:12px;color:#4b5563;padding:0 2px;'>"
        "Left: the selected spike location within the active mask. Right: the pixel spectrum with the detected band marked."
        "</div>"
    )
    out = widgets.Output()
    state = {"fig": None, "cid_pick": None}

    def close_current_figure():
        fig = state.get("fig")
        if fig is not None:
            cid_pick = state.get("cid_pick")
            if cid_pick is not None:
                try:
                    fig.canvas.mpl_disconnect(cid_pick)
                except Exception:
                    pass
                state["cid_pick"] = None
            try:
                plt.close(fig)
            except Exception:
                pass
            state["fig"] = None
        with out:
            clear_output(wait=True)

    corr_lookup = None
    if correction_df is not None and len(correction_df) > 0:
        corr_lookup = correction_df.copy()
        if {"row", "col", "wavelength_nm"}.issubset(corr_lookup.columns):
            corr_lookup["__key__"] = list(zip(
                corr_lookup["row"].astype(int),
                corr_lookup["col"].astype(int),
                np.round(corr_lookup["wavelength_nm"].astype(float), 6),
            ))
            corr_lookup = corr_lookup.set_index("__key__", drop=False)
        else:
            corr_lookup = None

    def ordered_df():
        if order_toggle.value == "pixel":
            sort_cols = [col for col in ["row", "col", "max_spike_score"] if col in spike_df.columns]
            return spike_df.sort_values(sort_cols).reset_index(drop=True) if sort_cols else spike_df.reset_index(drop=True)
        sort_cols = [col for col in ["max_spike_score", "row", "col"] if col in spike_df.columns]
        ascending = [False if col == "max_spike_score" else True for col in sort_cols]
        return spike_df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True) if sort_cols else spike_df.reset_index(drop=True)

    def render(i):
        sdf = ordered_df()
        if len(sdf) == 0:
            return
        i = max(0, min(int(i), len(sdf) - 1))
        if idx_slider.value != i:
            idx_slider.value = i
            return
        rec = sdf.iloc[i]
        row = int(rec["row"])
        col = int(rec["col"])
        band = int(rec["worst_band_index"])
        wavelength = float(rec["worst_wavelength_nm"])
        score = float(rec["max_spike_score"]) if "max_spike_score" in rec.index else np.nan
        amplitude = float(rec["spike_amplitude_DN"]) if "spike_amplitude_DN" in rec.index else float(rec.get("worst_amplitude", np.nan))

        corr_row = None
        if corr_lookup is not None:
            key = (row, col, round(wavelength, 6))
            if key in corr_lookup.index:
                corr_match = corr_lookup.loc[[key]]
                corr_row = corr_match.iloc[0] if len(corr_match) > 0 else None

        info = [
            f"<b>Spike {i + 1} / {len(sdf)}</b>",
            f"Pixel: ({row}, {col})",
            f"Band: {band} at {wavelength:.2f} nm",
            f"Spike score: {_format_metric(score, digits=4)}",
            f"Spike magnitude: {_format_metric(amplitude, digits=4)} DN",
        ]
        if "spike_status" in rec.index and pd.notna(rec["spike_status"]):
            info.append(f"Status: {html.escape(str(rec['spike_status']).replace('_', ' '))}")
        if corr_row is not None:
            for src, label in [
                ("original_value_DN", "Original value"),
                ("corrected_value_DN", "Corrected value"),
                ("poly_degree", "Polynomial degree"),
                ("bic", "BIC"),
            ]:
                if src in corr_row.index and pd.notna(corr_row[src]):
                    val = corr_row[src]
                    if isinstance(val, (float, np.floating)):
                        info.append(f"{label}: {float(val):.4g}")
                    else:
                        info.append(f"{label}: {val}")
        info_html.value = (
            "<div style='padding:10px 12px;border:1px solid #d7dee8;border-radius:8px;background:#fbfdff;"
            "font-size:12px;color:#172033;line-height:1.55;'>"
            + "<span style='display:inline-block;margin-right:18px;'>"
            + "</span><span style='display:inline-block;margin-right:18px;'>".join(info)
            + "</span></div>"
        )

        spec_orig = cube_original[:, row, col]
        spec_corr = None if cube_corrected is None else cube_corrected[:, row, col]

        with out:
            close_current_figure()
            clear_output(wait=True)
            with plt.ioff():
                fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.28]})
            fig.patch.set_facecolor("white")
            state["fig"] = fig
            axes[0].imshow(false_rgb)
            if show_mask_chk.value:
                axes[0].imshow(analysis_mask, cmap="Greens", alpha=0.28, interpolation="nearest")
            spike_map = make_spike_map(np.asarray(analysis_mask).shape, spike_df)
            axes[0].imshow(spike_map, cmap=_spike_overlay_cmap(), interpolation="nearest")
            axes[0].scatter([col], [row], s=105, facecolors="none", edgecolors="white", linewidths=2.0, label="Selected spike")
            axes[0].scatter([col], [row], s=36, color="#d62728", linewidths=0, zorder=4)
            axes[0].set_title("Detected spike location", fontsize=11, fontweight="bold", color="#111827")
            axes[0].axis("off")

            axes[1].plot(waves, spec_orig, linewidth=1.65, color="#111827", label="Original spectrum")
            if spec_corr is not None:
                axes[1].plot(waves, spec_corr, linewidth=1.55, color="#3B7DD8", label="Corrected spectrum")
            shade_excluded_wavelength_ranges(axes[1], waves, excluded_wavelength_ranges)
            axes[1].axvline(wavelength, linestyle="--", linewidth=1.2, color="#d62728", label="Detected spike band")
            axes[1].scatter([wavelength], [spec_orig[band]], color="#d62728", s=28, zorder=4)
            axes[1].set_title("Original vs corrected pixel spectrum", fontsize=11, fontweight="bold", color="#111827")
            axes[1].set_xlabel("Wavelength (nm)")
            axes[1].set_ylabel("Counts (DN)")
            axes[1].grid(True, axis="y", color="#d6dee8", linewidth=0.8, alpha=0.75)
            axes[1].spines["top"].set_visible(False)
            axes[1].spines["right"].set_visible(False)
            axes[1].legend(loc="best", frameon=True, framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)
            plt.tight_layout()

            def _pick_spike(event):
                if event.inaxes != axes[0] or event.xdata is None or event.ydata is None:
                    return
                click_col = int(round(event.xdata))
                click_row = int(round(event.ydata))
                distances = (sdf["row"].astype(int) - click_row) ** 2 + (sdf["col"].astype(int) - click_col) ** 2
                nearest_idx = int(distances.idxmin())
                nearest = sdf.loc[nearest_idx]
                if int((nearest["row"] - click_row) ** 2 + (nearest["col"] - click_col) ** 2) > 9:
                    return
                chosen_pos = int(np.where(sdf.index.to_numpy() == nearest_idx)[0][0])
                idx_slider.value = chosen_pos

            state["cid_pick"] = fig.canvas.mpl_connect("button_press_event", _pick_spike)
            display(fig.canvas)

    def _prev(_):
        render(idx_slider.value - 1)

    def _next(_):
        render(idx_slider.value + 1)

    def _order(change):
        idx_slider.max = max(len(spike_df) - 1, 0)
        render(min(idx_slider.value, idx_slider.max))

    prev_btn.on_click(_prev)
    next_btn.on_click(_next)
    show_mask_chk.observe(lambda change: render(idx_slider.value) if change["name"] == "value" else None, names="value")
    idx_slider.observe(lambda change: render(change["new"]) if change["name"] == "value" else None, names="value")
    order_toggle.observe(_order, names="value")

    viewer = widgets.VBox(
        [
            header_html,
            widgets.HBox([
                order_toggle,
                idx_slider,
                prev_btn,
                next_btn,
                show_mask_chk,
            ], layout=widgets.Layout(gap="8px", align_items="center", flex_flow="row wrap")),
            info_html,
            out,
            caption_html,
        ],
        layout=widgets.Layout(gap="8px", padding="0"),
    )
    viewer._hyperspectral_close = close_current_figure
    viewer._hyperspectral_disposable = True
    render(0)
    return viewer


def build_lazy_spike_viewer(
    cube_original,
    cube_corrected,
    waves,
    false_rgb,
    analysis_mask,
    spike_df,
    correction_df=None,
    half_window=5,
    metadata=None,
):
    if spike_df is None or len(spike_df) == 0:
        return build_spike_viewer(
            cube_original=cube_original,
            cube_corrected=cube_corrected,
            waves=waves,
            false_rgb=false_rgb,
            analysis_mask=analysis_mask,
            spike_df=spike_df,
            correction_df=correction_df,
            half_window=half_window,
            metadata=metadata,
        )

    build_btn = widgets.Button(
        description="Open spike inspection",
        icon="search",
        tooltip="Render the interactive spike browser.",
        layout=widgets.Layout(width="190px"),
    )
    status_html = widgets.HTML(
        "<span style='font-size:12px;color:#4b5563;'>Spike inspection is rendered only when opened.</span>"
    )
    body_out = widgets.Output()
    state = {"widget": None}

    def close_current():
        current = state.get("widget")
        close = getattr(current, "_hyperspectral_close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        state["widget"] = None
        with body_out:
            clear_output(wait=True)

    def build_once(_=None):
        if state.get("widget") is not None:
            return
        build_btn.disabled = True
        status_html.value = "<span style='font-size:12px;color:#4b5563;'>Rendering spike inspection...</span>"
        try:
            widget = build_spike_viewer(
                cube_original=cube_original,
                cube_corrected=cube_corrected,
                waves=waves,
                false_rgb=false_rgb,
                analysis_mask=analysis_mask,
                spike_df=spike_df,
                correction_df=correction_df,
                half_window=half_window,
                metadata=metadata,
            )
            state["widget"] = widget
            with body_out:
                clear_output(wait=True)
                display(widget)
            status_html.value = "<span style='font-size:12px;color:#166534;'>Spike inspection ready.</span>"
        except Exception as exc:
            build_btn.disabled = False
            status_html.value = (
                "<span style='font-size:12px;color:#991b1b;'>"
                f"Spike inspection failed: {html.escape(type(exc).__name__)}: {html.escape(str(exc))}"
                "</span>"
            )

    build_btn.on_click(build_once)
    panel = widgets.VBox(
        [
            widgets.HTML(
                "<div style='font-size:12px;color:#374151;line-height:1.45;'>"
                "Open this section to inspect individual spike spectra and pixel locations."
                "</div>"
            ),
            widgets.HBox([build_btn, status_html], layout=widgets.Layout(gap="10px", align_items="center", flex_flow="row wrap")),
            body_out,
        ],
        layout=widgets.Layout(gap="8px"),
    )
    accordion = widgets.Accordion(children=[panel])
    accordion.set_title(0, "Spike inspection")
    accordion.selected_index = None

    def on_open(change):
        if change.get("name") == "selected_index" and change.get("new") == 0:
            build_once()

    accordion.observe(on_open, names="selected_index")
    accordion._hyperspectral_close = close_current
    accordion._hyperspectral_disposable = True
    return accordion


def launch_spike_viewer(
    cube_original,
    cube_corrected,
    waves,
    false_rgb,
    analysis_mask,
    spike_df,
    correction_df=None,
    half_window=5,
    metadata=None,
):
    display(build_spike_viewer(
        cube_original=cube_original,
        cube_corrected=cube_corrected,
        waves=waves,
        false_rgb=false_rgb,
        analysis_mask=analysis_mask,
        spike_df=spike_df,
        correction_df=correction_df,
        half_window=half_window,
        metadata=metadata,
    ))


__all__ = [
    "build_spike_diagnostics_tables",
    "build_lazy_spike_diagnostics_tables",
    "build_lazy_spike_viewer",
    "build_spike_viewer",
    "launch_spike_viewer",
    "render_spike_stats_html",
    "summarize_spikes_by_row",
    "summarize_spikes_by_wavelength",
]
