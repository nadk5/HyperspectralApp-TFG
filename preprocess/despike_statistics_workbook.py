"""Excel statistics summary for despiking diagnostic workbooks."""

from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd


def build_statistics_summary_context(df_rows, df_wave, df_defect, df_matrix):
    total_spikes = int(df_rows["spike_count"].sum())
    total_rows = len(df_rows)
    total_wavelengths = len(df_wave)

    max_spikes_val = df_rows["spike_count"].max()
    tied_spikes = df_rows[df_rows["spike_count"] == max_spikes_val]["row_index_y"].tolist()
    worst_row_spikes = (
        f"{len(tied_spikes)} rows tied at {int(max_spikes_val):,}"
        if len(tied_spikes) > 1
        else f"Row {int(tied_spikes[0])}"
    )

    max_pct_val = df_rows["percent_affected_pixels"].max()
    tied_pct = df_rows[df_rows["percent_affected_pixels"] == max_pct_val]["row_index_y"].tolist()
    worst_row_pct = (
        f"{len(tied_pct)} rows tied at {max_pct_val:.0f}%"
        if len(tied_pct) > 1
        else f"Row {int(tied_pct[0])}"
    )

    worst_wave_nm = df_wave.loc[df_wave["spike_count"].idxmax(), "wavelength_nm"]
    mean_score = df_rows["mean_spike_score"].mean()
    max_score = df_rows["max_spike_score"].max()
    max_score_row = int(df_rows.loc[df_rows["max_spike_score"].idxmax(), "row_index_y"])
    rows_100pct = int((df_rows["percent_affected_pixels"] == 100).sum())
    rows_lt5pct = int((df_rows["percent_affected_pixels"] < 5).sum())

    sb_rows = df_defect[df_defect["Defect label"] == "Row-wide single-band defect"]
    si_rows = df_defect[df_defect["Defect label"] == "Severe isolated defects"]
    mb_rows = df_defect[df_defect["Defect label"] == "Row-wide multi-band defect"]
    rn_rows = df_defect[df_defect["Defect label"] == "Localized random noise"]
    mx_rows = df_defect[df_defect["Defect label"] == "Mixed / uncertain"]

    sb_spikes = int(sb_rows["Total spikes"].sum())
    si_spikes = int(si_rows["Total spikes"].sum())
    top18_share = 100.0 * int(df_wave.nlargest(18, "spike_count")["spike_count"].sum()) / total_spikes

    all_rows_df = df_rows.sort_values("spike_count", ascending=False).copy()
    defect_map = df_defect.set_index("Row")["Defect label"].to_dict()
    dom_share_map = df_defect.set_index("Row")["Dominant wavelength share %"].to_dict()
    consistency_map = df_defect.set_index("Row")["Row consistency score"].to_dict()
    all_rows_df["defect_label"] = all_rows_df["row_index_y"].map(lambda r: defect_map.get(int(r), ""))
    all_rows_df["dom_share_pct"] = all_rows_df["row_index_y"].map(lambda r: dom_share_map.get(int(r), np.nan))
    all_rows_df["row_consistency"] = all_rows_df["row_index_y"].map(lambda r: consistency_map.get(int(r), np.nan))

    all_wave_df = df_wave.sort_values("spike_count", ascending=False).copy()
    matrix_cols = [c for c in df_matrix.columns if c != "Row"]
    wave_aff = {col: int((df_matrix[col] > 0).sum()) for col in matrix_cols}
    all_wave_df["affected_rows"] = all_wave_df["wavelength_nm"].map(lambda w: wave_aff.get(w, 0))

    return {
        "total_spikes": total_spikes,
        "total_rows": total_rows,
        "total_wavelengths": total_wavelengths,
        "worst_row_spikes": worst_row_spikes,
        "worst_row_pct": worst_row_pct,
        "worst_wave_nm": worst_wave_nm,
        "mean_score": mean_score,
        "max_score": max_score,
        "max_score_row": max_score_row,
        "rows_100pct": rows_100pct,
        "rows_lt5pct": rows_lt5pct,
        "sb_rows": sb_rows,
        "si_rows": si_rows,
        "mb_rows": mb_rows,
        "rn_rows": rn_rows,
        "mx_rows": mx_rows,
        "sb_spikes": sb_spikes,
        "si_spikes": si_spikes,
        "top18_share": top18_share,
        "all_rows_df": all_rows_df,
        "all_wave_df": all_wave_df,
    }


def add_statistics_sheet_to_workbook_bytes(workbook_bytes):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        bundled_site_packages = os.path.join(
            os.path.expanduser("~"),
            ".cache",
            "codex-runtimes",
            "codex-primary-runtime",
            "dependencies",
            "python",
            "Lib",
            "site-packages",
        )
        if os.path.isdir(bundled_site_packages) and bundled_site_packages not in sys.path:
            sys.path.append(bundled_site_packages)

    from openpyxl import load_workbook
    from openpyxl.chart import BarChart, ScatterChart, Reference, Series
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    source = io.BytesIO(workbook_bytes)
    wb = load_workbook(source)
    source.seek(0)
    df_rows = pd.read_excel(source, sheet_name="Spikes by image row")
    source.seek(0)
    df_wave = pd.read_excel(source, sheet_name="Spikes by wavelength")
    source.seek(0)
    df_defect = pd.read_excel(source, sheet_name="Row defect profile")
    source.seek(0)
    df_matrix = pd.read_excel(source, sheet_name="Row wavelength matrix")
    ctx = build_statistics_summary_context(df_rows, df_wave, df_defect, df_matrix)

    total_spikes = ctx["total_spikes"]
    total_rows = ctx["total_rows"]
    total_wavelengths = ctx["total_wavelengths"]
    worst_row_spikes = ctx["worst_row_spikes"]
    worst_row_pct = ctx["worst_row_pct"]
    worst_wave_nm = ctx["worst_wave_nm"]
    mean_score = ctx["mean_score"]
    max_score = ctx["max_score"]
    max_score_row = ctx["max_score_row"]
    rows_100pct = ctx["rows_100pct"]
    rows_lt5pct = ctx["rows_lt5pct"]
    sb_rows = ctx["sb_rows"]
    si_rows = ctx["si_rows"]
    mb_rows = ctx["mb_rows"]
    rn_rows = ctx["rn_rows"]
    mx_rows = ctx["mx_rows"]
    sb_spikes = ctx["sb_spikes"]
    si_spikes = ctx["si_spikes"]
    top18_share = ctx["top18_share"]
    all_rows_df = ctx["all_rows_df"]
    all_wave_df = ctx["all_wave_df"]

    c_dark = "1A2744"
    c_mid = "2E4A8C"
    c_accent = "3B7DD8"
    c_light = "C8D9F5"
    c_vlight = "EEF3FC"
    c_red = "C0392B"
    c_red_l = "FADBD8"
    c_orange = "D35400"
    c_ora_l = "FDEBD0"
    c_green = "1E8449"
    c_grn_l = "D5F5E3"
    c_purple = "6C3483"
    c_pur_l = "E8DAEF"
    c_teal = "0E7C7B"
    c_tea_l = "D0ECE7"
    c_grey = "F5F5F5"
    c_white = "FFFFFF"
    dot = "\u00b7"
    dash = "\u2014"
    block = "\u258c"

    def fill(h):
        return PatternFill("solid", start_color=h, fgColor=h)

    def afont(bold=False, color=c_dark, size=10, italic=False):
        return Font(name="Arial", bold=bold, color=color, size=size, italic=italic)

    def tborder():
        side = Side(style="thin", color="D0D0D0")
        return Border(top=side, bottom=side, left=side, right=side)

    def sc(ws, row, col, value, bold=False, color=c_dark, size=10, bg=None, align="left", wrap=False, fmt=None, italic=False):
        cell = ws.cell(row=row, column=col, value=value)
        cell.font = afont(bold=bold, color=color, size=size, italic=italic)
        cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=wrap)
        if bg:
            cell.fill = fill(bg)
        if fmt:
            cell.number_format = fmt
        cell.border = tborder()
        return cell

    def rh(ws, row, h):
        ws.row_dimensions[row].height = h

    def cw(ws, col, w):
        ws.column_dimensions[get_column_letter(col)].width = w

    def section_header(ws, row, text, ncols=10, bg=c_mid):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
        cell = ws.cell(row=row, column=1, value=f"  {block} {text}")
        cell.font = Font(name="Arial", bold=True, color=c_white, size=10)
        cell.fill = fill(bg)
        cell.alignment = Alignment(horizontal="left", vertical="center")
        rh(ws, row, 20)

    def spacer(ws, row, h=8):
        rh(ws, row, h)

    def tbl_header(ws, row, headers, bg=c_accent):
        for ci, h in enumerate(headers, start=1):
            sc(ws, row, ci, h, bold=True, color=c_white, size=9, bg=bg, align="center", wrap=True)
        rh(ws, row, 26)

    for name in ["Statistics", "_ChartData"]:
        if name in wb.sheetnames:
            del wb[name]

    ws = wb.create_sheet("Statistics", 0)
    wcd = wb.create_sheet("_ChartData")
    ws.sheet_view.showGridLines = False
    wcd.sheet_state = "hidden"

    for i, width in enumerate([12.33, 13, 13, 13, 16, 10.66, 13, 11, 23.89, 7.78], start=1):
        cw(ws, i, width)

    ws.merge_cells("A1:J1")
    cell = ws["A1"]
    cell.value = f"  HYPERSPECTRAL SPIKE DIAGNOSTIC  {dot}  STATISTICS SUMMARY"
    cell.font = Font(name="Arial", bold=True, color=c_white, size=14)
    cell.fill = fill(c_dark)
    cell.alignment = Alignment(horizontal="left", vertical="center")
    rh(ws, 1, 34)

    ws.merge_cells("A2:J2")
    cell = ws["A2"]
    cell.value = f"  {total_rows} affected rows  {dot}  {total_wavelengths} affected wavelengths  {dot}  {total_spikes:,} total spikes detected"
    cell.font = Font(name="Arial", italic=True, color="AABBCC", size=9)
    cell.fill = fill(c_dark)
    cell.alignment = Alignment(horizontal="left", vertical="center")
    rh(ws, 2, 15)
    spacer(ws, 3, 6)

    section_header(ws, 4, "OVERVIEW METRICS")
    spacer(ws, 5, 5)

    def write_card(ws, top_row, left_col, label, value, bg_lbl=c_accent, bg_val=c_vlight, val_color=c_dark, val_size=13, note=None):
        lc, rc = left_col, left_col + 1
        ws.merge_cells(start_row=top_row, start_column=lc, end_row=top_row, end_column=rc)
        cell = ws.cell(row=top_row, column=lc, value=label)
        cell.font = Font(name="Arial", bold=True, color=c_white, size=8)
        cell.fill = fill(bg_lbl)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = tborder()
        ws.merge_cells(start_row=top_row + 1, start_column=lc, end_row=top_row + 2, end_column=rc)
        cell = ws.cell(row=top_row + 1, column=lc, value=value)
        cell.font = Font(name="Arial", bold=True, color=val_color, size=val_size)
        cell.fill = fill(bg_val)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = tborder()
        if note:
            ws.merge_cells(start_row=top_row + 3, start_column=lc, end_row=top_row + 3, end_column=rc)
            cell = ws.cell(row=top_row + 3, column=lc, value=note)
            cell.font = Font(name="Arial", italic=True, color="888888", size=7)
            cell.fill = fill(bg_val)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = tborder()
        rh(ws, top_row, 16)
        rh(ws, top_row + 1, 22)
        rh(ws, top_row + 2, 10)
        if note:
            rh(ws, top_row + 3, 12)

    for lc, lbl, val, bgl, bgv, vc, vs, note in [
        (1, "TOTAL SPIKES", f"{total_spikes:,}", c_accent, c_vlight, c_dark, 13, None),
        (3, "AFFECTED ROWS", f"{total_rows}", c_accent, c_vlight, c_dark, 13, None),
        (5, "AFFECTED WAVELENGTHS", f"{total_wavelengths}", c_accent, c_vlight, c_dark, 13, None),
        (7, "FULLY CORRUPTED ROWS", f"{rows_100pct}", c_red, c_red_l, c_red, 13, "100% pixels affected"),
        (9, "NEAR-CLEAN ROWS", f"{rows_lt5pct}", c_green, c_grn_l, c_green, 13, "<5% pixels affected"),
    ]:
        write_card(ws, 6, lc, lbl, val, bg_lbl=bgl, bg_val=bgv, val_color=vc, val_size=vs, note=note)

    spacer(ws, 10, 5)
    for lc, lbl, val, bgl, bgv, vc, vs, note in [
        (1, "WORST ROW (SPIKES)", worst_row_spikes, c_red, c_red_l, c_red, 10, None),
        (3, "WORST ROW (% AFFECTED)", worst_row_pct, c_orange, c_ora_l, c_orange, 10, None),
        (5, "WORST WAVELENGTH", f"{worst_wave_nm:.3f} nm", c_mid, c_light, c_dark, 12, None),
        (7, "MEAN SPIKE SCORE", f"{mean_score:.2f}", c_teal, c_tea_l, c_teal, 13, "across all rows"),
        (9, "MAX SPIKE SCORE", f"{max_score:.2f}", c_purple, c_pur_l, c_purple, 13, f"Row {max_score_row}"),
    ]:
        write_card(ws, 11, lc, lbl, val, bg_lbl=bgl, bg_val=bgv, val_color=vc, val_size=vs, note=note)

    spacer(ws, 15, 5)
    for lc, lbl, val, bgl, bgv, vc, vs, note in [
        (1, "SINGLE-BAND DEFECT ROWS", f"{len(sb_rows)}", c_red, c_red_l, c_red, 13, f"{100 * sb_spikes / total_spikes:.1f}% of all spikes"),
        (3, "SEVERE ISOLATED ROWS", f"{len(si_rows)}", c_orange, c_ora_l, c_orange, 13, f"{100 * si_spikes / total_spikes:.1f}% of all spikes"),
        (5, "MULTI-BAND DEFECT ROWS", f"{len(mb_rows)}", c_purple, c_pur_l, c_purple, 13, "if any"),
        (7, "TOP-18 WAVELENGTH SHARE", f"{top18_share:.1f}%", c_mid, c_light, c_dark, 13, "of total spikes"),
        (9, "MIXED / UNCERTAIN ROWS", f"{len(mx_rows)}", c_teal, c_tea_l, c_teal, 13, "see defect profile"),
    ]:
        write_card(ws, 16, lc, lbl, val, bg_lbl=bgl, bg_val=bgv, val_color=vc, val_size=vs, note=note)

    spacer(ws, 20, 8)
    r = 21
    section_header(ws, r, f"ALL AFFECTED ROWS {dash} RANKED BY SPIKE COUNT  ({total_rows} rows)")
    tbl_header(ws, r + 1, ["Row (y)", "Total Spikes", "% Affected Px", "Mean Score", "Max Score", "Dom. Wavelength", "Dom. Share %", "Row Consistency", "Defect Label", ""])
    dr = r + 2
    for i, (_, rd) in enumerate(all_rows_df.iterrows()):
        bg = c_white if i % 2 == 0 else c_grey
        values = [
            int(rd["row_index_y"]),
            int(rd["spike_count"]),
            rd["percent_affected_pixels"] / 100.0,
            rd["mean_spike_score"],
            rd["max_spike_score"],
            str(rd["top_1_affected_wavelength"]).replace(" nm", "") if pd.notna(rd["top_1_affected_wavelength"]) else "",
            (rd["dom_share_pct"] / 100.0) if pd.notna(rd["dom_share_pct"]) else "",
            rd["row_consistency"] if pd.notna(rd["row_consistency"]) else "",
            rd["defect_label"],
        ]
        formats = [None, "#,##0", "0.0%", "0.00", "0.00", None, "0.0%", "0.00", None]
        for ci, (val, fmt) in enumerate(zip(values, formats), start=1):
            sc(ws, dr + i, ci, val, size=9, align="center", bg=bg, fmt=fmt)
        rh(ws, dr + i, 15)

    n_dr = len(all_rows_df)
    ws.conditional_formatting.add(f"B{dr}:B{dr + n_dr - 1}", ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="3B7DD8"))
    ws.conditional_formatting.add(f"C{dr}:C{dr + n_dr - 1}", ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF", mid_type="num", mid_value=0.5, mid_color="FFC000", end_type="num", end_value=1.0, end_color="C00000"))
    ws.conditional_formatting.add(f"D{dr}:D{dr + n_dr - 1}", ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="C0392B"))
    ws.conditional_formatting.add(f"E{dr}:E{dr + n_dr - 1}", ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="6C3483"))
    end_r = dr + n_dr
    spacer(ws, end_r, 8)

    wr = end_r + 1
    section_header(ws, wr, f"ALL AFFECTED WAVELENGTHS {dash} RANKED BY SPIKE COUNT  ({total_wavelengths} wavelengths)")
    tbl_header(ws, wr + 1, ["Wavelength (nm)", "Band Index", "Total Spikes", "% of Total", "Mean Score", "Max Score", "Affected Rows", "", "", ""])
    wdr = wr + 2
    for i, (_, row) in enumerate(all_wave_df.iterrows()):
        bg = c_white if i % 2 == 0 else c_grey
        values = [
            f"{row['wavelength_nm']:.3f}",
            int(row["band_index"]),
            int(row["spike_count"]),
            row["percentage_of_total_spikes"] / 100.0,
            row["mean_spike_score"],
            row["max_spike_score"],
            int(row["affected_rows"]),
        ]
        formats = [None, None, "#,##0", "0.00%", "0.00", "0.00", "#,##0"]
        for ci, (val, fmt) in enumerate(zip(values, formats), start=1):
            sc(ws, wdr + i, ci, val, size=9, align="center", bg=bg, fmt=fmt)
        rh(ws, wdr + i, 15)

    n_wr = len(all_wave_df)
    ws.conditional_formatting.add(f"C{wdr}:C{wdr + n_wr - 1}", ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="3B7DD8"))
    ws.conditional_formatting.add(f"E{wdr}:E{wdr + n_wr - 1}", ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="C00000"))
    ws.conditional_formatting.add(f"G{wdr}:G{wdr + n_wr - 1}", ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="2E4A8C"))
    end_w = wdr + n_wr
    spacer(ws, end_w, 8)

    ar = end_w + 1
    section_header(ws, ar, "STRUCTURED ARTIFACT DIAGNOSIS")
    diag_items = [
        ("ROW-WIDE SINGLE-BAND DEFECT", c_red, c_red_l, "% affected > 80% AND dominant wavelength share > 80%", f"{len(sb_rows)} rows  ({100 * sb_spikes / total_spikes:.1f}% of spikes)", ", ".join(str(int(r)) for r in sb_rows["Row"].tolist())),
        ("SEVERE ISOLATED DEFECTS", c_orange, c_ora_l, "% affected < 20% AND (mean score > 25 OR max score > 40)", f"{len(si_rows)} rows  ({100 * si_spikes / total_spikes:.1f}% of spikes)", f"Low spatial extent {dash} see row table for details"),
        ("ROW-WIDE MULTI-BAND DEFECT", c_purple, c_pur_l, "% affected > 80% AND spikes per affected pixel > 1.5", f"{len(mb_rows)} rows", "None detected" if len(mb_rows) == 0 else ", ".join(str(int(r)) for r in mb_rows["Row"])),
        ("LOCALIZED RANDOM NOISE", c_green, c_grn_l, "% affected < 20% AND dominant wavelength share < 50%", f"{len(rn_rows)} rows", "None detected" if len(rn_rows) == 0 else f"{len(rn_rows)} rows {dash} see Row defect profile sheet"),
        ("MIXED / UNCERTAIN", c_teal, c_tea_l, "Does not cleanly fit any category above", f"{len(mx_rows)} rows", "None detected" if len(mx_rows) == 0 else ", ".join(str(int(r)) for r in mx_rows["Row"])),
    ]
    dh = ar + 1
    for label, scol, span in [("Category", 1, 1), ("Detection Rule", 2, 5), ("Summary", 7, 2), ("Notes", 9, 2)]:
        ws.merge_cells(start_row=dh, start_column=scol, end_row=dh, end_column=scol + span - 1)
        cell = ws.cell(row=dh, column=scol, value=label)
        cell.font = Font(name="Arial", bold=True, color=c_white, size=9)
        cell.fill = fill(c_accent)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = tborder()
    rh(ws, dh, 18)

    ddr = dh + 1
    for i, (label, fg, bg, rule, summary, notes) in enumerate(diag_items):
        cell = ws.cell(row=ddr + i, column=1, value=label)
        cell.font = Font(name="Arial", bold=True, color=fg, size=9)
        cell.fill = fill(bg)
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = tborder()
        ws.merge_cells(start_row=ddr + i, start_column=2, end_row=ddr + i, end_column=6)
        cell = ws.cell(row=ddr + i, column=2, value=rule)
        cell.font = Font(name="Arial", italic=True, color=c_dark, size=8)
        cell.fill = fill(c_grey)
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = tborder()
        ws.merge_cells(start_row=ddr + i, start_column=7, end_row=ddr + i, end_column=8)
        cell = ws.cell(row=ddr + i, column=7, value=summary)
        cell.font = Font(name="Arial", bold=True, color=fg, size=9)
        cell.fill = fill(bg)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = tborder()
        ws.merge_cells(start_row=ddr + i, start_column=9, end_row=ddr + i, end_column=10)
        cell = ws.cell(row=ddr + i, column=9, value=notes)
        cell.font = Font(name="Arial", color=c_dark, size=8)
        cell.fill = fill(c_grey)
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = tborder()
        rh(ws, ddr + i, 20)

    end_diag = ddr + len(diag_items)
    spacer(ws, end_diag, 8)

    def write_block(ws, start_row, headers, rows):
        for ci, h in enumerate(headers, start=1):
            wcd.cell(start_row, ci, h)
        for ri, row_vals in enumerate(rows):
            for ci, value in enumerate(row_vals, start=1):
                wcd.cell(start_row + 1 + ri, ci, value)
        return start_row + 1, start_row + len(rows)

    top20r = all_rows_df.head(20)
    b1_s, b1_e = write_block(wcd, 1, ["Row", "Spikes", "MeanScore"], [(f"R{int(r['row_index_y'])}", int(r["spike_count"]), round(float(r["mean_spike_score"]), 2)) for _, r in top20r.iterrows()])
    top20w = all_wave_df.head(20)
    b2_s, b2_e = write_block(wcd, 25, ["Wavelength", "Spikes", "MeanScore"], [(f"{r['wavelength_nm']:.1f}", int(r["spike_count"]), round(float(r["mean_spike_score"]), 2)) for _, r in top20w.iterrows()])

    sb_p = df_defect[df_defect["Defect label"] == "Row-wide single-band defect"][["Row", "Dominant wavelength"]].dropna()
    si_p = df_defect[df_defect["Defect label"] == "Severe isolated defects"][["Row", "Dominant wavelength"]].dropna()
    ot_p = df_defect[~df_defect["Defect label"].isin(["Row-wide single-band defect", "Severe isolated defects"])][["Row", "Dominant wavelength"]].dropna()
    scatter_start = 50
    for col, title in [(1, "Row_SB"), (2, "WL_SB"), (4, "Row_SI"), (5, "WL_SI"), (7, "Row_OT"), (8, "WL_OT")]:
        wcd.cell(scatter_start, col, title)
    for i, (_, row) in enumerate(sb_p.iterrows()):
        wcd.cell(scatter_start + 1 + i, 1, int(row["Row"]))
        wcd.cell(scatter_start + 1 + i, 2, float(row["Dominant wavelength"]))
    for i, (_, row) in enumerate(si_p.iterrows()):
        wcd.cell(scatter_start + 1 + i, 4, int(row["Row"]))
        wcd.cell(scatter_start + 1 + i, 5, float(row["Dominant wavelength"]))
    for i, (_, row) in enumerate(ot_p.iterrows()):
        wcd.cell(scatter_start + 1 + i, 7, int(row["Row"]))
        wcd.cell(scatter_start + 1 + i, 8, float(row["Dominant wavelength"]))

    score_start = 120
    wcd.cell(score_start, 1, "Rank")
    wcd.cell(score_start, 2, "MeanScore")
    wcd.cell(score_start, 3, "MaxScore")
    sorted_scores = all_rows_df.sort_values("mean_spike_score", ascending=False).reset_index(drop=True)
    for i, (_, row) in enumerate(sorted_scores.iterrows()):
        wcd.cell(score_start + 1 + i, 1, i + 1)
        wcd.cell(score_start + 1 + i, 2, round(float(row["mean_spike_score"]), 2))
        wcd.cell(score_start + 1 + i, 3, round(float(row["max_spike_score"]), 2))
    n_scores = len(sorted_scores)

    cum_start = 270
    wcd.cell(cum_start, 1, "WLRank")
    wcd.cell(cum_start, 2, "CumPct")
    wave_sorted = all_wave_df.sort_values("spike_count", ascending=False).reset_index(drop=True)
    cumsum = 0
    for i, (_, row) in enumerate(wave_sorted.iterrows()):
        cumsum += row["spike_count"]
        wcd.cell(cum_start + 1 + i, 1, i + 1)
        wcd.cell(cum_start + 1 + i, 2, round(100.0 * cumsum / total_spikes, 3))
    n_cum = len(wave_sorted)

    cv_start = 380
    wcd.cell(cv_start, 1, "PctAffected")
    wcd.cell(cv_start, 2, "ScoreCV")
    for i, (_, row) in enumerate(df_defect.iterrows()):
        wcd.cell(cv_start + 1 + i, 1, round(float(row["% affected pixels"]), 4))
        wcd.cell(cv_start + 1 + i, 2, round(float(row["Score coefficient of variation"]), 4))
    n_cv = len(df_defect)

    chr_row = end_diag + 1
    section_header(ws, chr_row, "DIAGNOSTIC CHARTS")
    spacer(ws, chr_row + 1, 5)
    ctop = chr_row + 2

    def anchor(row, col_letter):
        return f"{col_letter}{row}"

    ch1 = BarChart()
    ch1.type = "bar"
    ch1.title = "Top 20 Rows by Spike Count"
    ch1.style = 2
    ch1.width = 14
    ch1.height = 13
    ch1.add_data(Reference(wcd, min_col=2, min_row=b1_s - 1, max_row=b1_e), titles_from_data=True)
    ch1.set_categories(Reference(wcd, min_col=1, min_row=b1_s, max_row=b1_e))
    if ch1.series:
        ch1.series[0].graphicalProperties.solidFill = c_accent
    ws.add_chart(ch1, anchor(ctop, "A"))

    ch2 = BarChart()
    ch2.type = "bar"
    ch2.title = "Top 20 Wavelengths by Spike Count"
    ch2.style = 2
    ch2.width = 14
    ch2.height = 13
    ch2.add_data(Reference(wcd, min_col=2, min_row=b2_s - 1, max_row=b2_e), titles_from_data=True)
    ch2.set_categories(Reference(wcd, min_col=1, min_row=b2_s, max_row=b2_e))
    if ch2.series:
        ch2.series[0].graphicalProperties.solidFill = "2E4A8C"
    ws.add_chart(ch2, anchor(ctop, "F"))

    ctop2 = ctop + 22
    ch3 = ScatterChart()
    ch3.title = "Row Index vs Dominant Wavelength  (by defect type)"
    ch3.x_axis.title = "Image Row (y)"
    ch3.y_axis.title = "Dominant Wavelength (nm)"
    ch3.style = 2
    ch3.width = 14
    ch3.height = 12
    for col_x, col_y, n, label, mc in [
        (1, 2, len(sb_p), "Single-band defect", "C0392B"),
        (4, 5, len(si_p), "Severe isolated", "E67E22"),
        (7, 8, len(ot_p), "Other", "1A7A4A"),
    ]:
        if n == 0:
            continue
        xv = Reference(wcd, min_col=col_x, min_row=scatter_start + 1, max_row=scatter_start + n)
        yv = Reference(wcd, min_col=col_y, min_row=scatter_start + 1, max_row=scatter_start + n)
        series = Series(yv, xv, title=label)
        series.marker.symbol = "circle"
        series.marker.size = 5
        series.marker.graphicalProperties.solidFill = mc
        series.marker.graphicalProperties.line.solidFill = mc
        series.graphicalProperties.line.noFill = True
        ch3.series.append(series)
    ws.add_chart(ch3, anchor(ctop2, "A"))

    ch4 = ScatterChart()
    ch4.title = f"Spike Score Distribution {dash} Rows Ranked by Mean Score"
    ch4.x_axis.title = "Row rank (1 = highest mean score)"
    ch4.y_axis.title = "Score"
    ch4.style = 2
    ch4.width = 14
    ch4.height = 12
    xr4 = Reference(wcd, min_col=1, min_row=score_start + 1, max_row=score_start + n_scores)
    for col, label, mc in [(2, "Mean Score", c_accent), (3, "Max Score", c_red)]:
        yr = Reference(wcd, min_col=col, min_row=score_start, max_row=score_start + n_scores)
        series = Series(yr, xr4, title=label)
        series.marker.symbol = "circle"
        series.marker.size = 3
        series.marker.graphicalProperties.solidFill = mc
        series.marker.graphicalProperties.line.solidFill = mc
        series.graphicalProperties.line.noFill = True
        ch4.series.append(series)
    ws.add_chart(ch4, anchor(ctop2, "F"))

    ctop3 = ctop2 + 22
    ch5 = ScatterChart()
    ch5.title = "Cumulative Spike Share by Wavelength Rank  (Pareto)"
    ch5.x_axis.title = "Wavelength rank (1 = most spikes)"
    ch5.y_axis.title = "% of total spikes (cumulative)"
    ch5.style = 2
    ch5.width = 14
    ch5.height = 12
    ser5 = Series(
        Reference(wcd, min_col=2, min_row=cum_start + 1, max_row=cum_start + n_cum),
        Reference(wcd, min_col=1, min_row=cum_start + 1, max_row=cum_start + n_cum),
        title="Cumulative %",
    )
    ser5.marker.symbol = "circle"
    ser5.marker.size = 3
    ser5.marker.graphicalProperties.solidFill = c_teal
    ser5.marker.graphicalProperties.line.solidFill = c_teal
    ser5.graphicalProperties.line.solidFill = c_teal
    ch5.series.append(ser5)
    ws.add_chart(ch5, anchor(ctop3, "A"))

    ch6 = ScatterChart()
    ch6.title = "% Affected Pixels vs Score CV  (noise fingerprint)"
    ch6.x_axis.title = "% Affected Pixels"
    ch6.y_axis.title = "Score Coefficient of Variation"
    ch6.style = 2
    ch6.width = 14
    ch6.height = 12
    ser6 = Series(
        Reference(wcd, min_col=2, min_row=cv_start + 1, max_row=cv_start + n_cv),
        Reference(wcd, min_col=1, min_row=cv_start + 1, max_row=cv_start + n_cv),
        title="Rows",
    )
    ser6.marker.symbol = "circle"
    ser6.marker.size = 4
    ser6.marker.graphicalProperties.solidFill = c_purple
    ser6.marker.graphicalProperties.line.solidFill = c_purple
    ser6.graphicalProperties.line.noFill = True
    ch6.series.append(ser6)
    ws.add_chart(ch6, anchor(ctop3, "F"))

    ws.freeze_panes = "A3"
    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()
