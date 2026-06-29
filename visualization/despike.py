"""Despiking visualization and spike summary helpers."""

from __future__ import annotations

import html

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from preprocess.despike_diagnostics import build_row_defect_profile, build_row_wavelength_matrix
from visualization.spectra import compute_mode_spectrum, plot_mean_mode_curves
from preprocess.wavelength_exclusions import shade_excluded_wavelength_ranges


def make_spike_map(mask_shape, spike_df):
    spike_map = np.zeros(mask_shape, dtype=np.uint8)
    if spike_df is None or len(spike_df) == 0:
        return spike_map
    rows = spike_df["row"].to_numpy(dtype=int, copy=False)
    cols = spike_df["col"].to_numpy(dtype=int, copy=False)
    spike_map[rows, cols] = 1
    return spike_map


def _spike_overlay_cmap():
    return ListedColormap([
        (0.0, 0.0, 0.0, 0.0),
        (0.45, 0.0, 0.0, 0.95),
    ])


def plot_detected_spike_map_figure(false_rgb, analysis_mask, spike_outlier_df, title="All detected spike pixels"):
    spike_outlier_map = make_spike_map(np.asarray(analysis_mask).shape, spike_outlier_df)
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(false_rgb, interpolation="nearest")
    ax.imshow(analysis_mask, cmap="Greens", alpha=0.28, interpolation="nearest")
    ax.imshow(spike_outlier_map, cmap=_spike_overlay_cmap(), interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_spectral_envelope(waves, spectra, title="Facade spectral envelope", display_mode="mean", excluded_wavelength_ranges=None):
    min_spectrum = spectra.min(axis=1)
    max_spectrum = spectra.max(axis=1)
    mean_spectrum = spectra.mean(axis=1)
    normalized_display_mode = str(display_mode or "mean").strip().lower()
    mode_spectrum = (
        compute_mode_spectrum(spectra)
        if normalized_display_mode in {"mode", "mode only", "both", "mean+mode", "mean + mode", "mean_mode"}
        else None
    )
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(waves, min_spectrum, max_spectrum, alpha=0.25)
    plot_mean_mode_curves(
        ax, waves, "Selection", mean_spectrum, mode_spectrum,
        base_color="black", display_mode=display_mode,
    )
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("DN")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_cube_spectral_envelope(
    waves,
    min_spectrum,
    max_spectrum,
    mean_spectrum,
    *,
    title="Whole-scene spectral envelope",
    excluded_wavelength_ranges=None,
):
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.fill_between(waves, min_spectrum, max_spectrum, color="#4c78a8", alpha=0.20, label="Min-max envelope")
    ax.plot(waves, mean_spectrum, color="black", linewidth=1.8, label="Whole-scene mean")
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("DN")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_detected_spike_map(false_rgb, analysis_mask, spike_outlier_df, title="All detected spike pixels"):
    return plot_detected_spike_map_figure(false_rgb, analysis_mask, spike_outlier_df, title=title)


def summarize_spike_wavelengths(spike_df):
    if spike_df is None or len(spike_df) == 0:
        return pd.DataFrame(columns=["worst_wavelength_nm", "n_spikes", "max_score", "mean_score"])

    return (
        spike_df.groupby("worst_wavelength_nm")
        .agg(
            n_spikes=("worst_wavelength_nm", "size"),
            max_score=("max_spike_score", "max"),
            mean_score=("max_spike_score", "mean"),
        )
        .reset_index()
        .sort_values("worst_wavelength_nm")
        .reset_index(drop=True)
    )


def _format_count(value):
    try:
        return f"{int(value):,}"
    except Exception:
        return "0"


def _format_metric(value, digits=3):
    if value is None or pd.isna(value):
        return "n/a"
    try:
        value = float(value)
    except Exception:
        return str(value)
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}g}"


def _spike_correction_count(correction_df):
    if correction_df is None or len(correction_df) == 0:
        return 0
    if "corrected" in correction_df.columns:
        return int(correction_df["corrected"].fillna(False).astype(bool).sum())
    return int(len(correction_df))


def _style_spike_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#d6dee8", linewidth=0.8, alpha=0.75)
    ax.tick_params(colors="#172033", labelsize=9)
    ax.xaxis.label.set_color("#172033")
    ax.yaxis.label.set_color("#172033")


def _structured_heatmap_cmap():
    return LinearSegmentedColormap.from_list(
        "structured_spike_heatmap",
        [
            (0.00, "#d5dde8"),
            (0.08, "#c8e4f7"),
            (0.45, "#2f7d6a"),
            (1.00, "#d62728"),
        ],
    )


def _spike_status_html(spike_count, corrected_count=0, threshold=None):
    parts = [
        ("Detected spikes", _format_count(spike_count)),
        ("Modified/corrected", _format_count(corrected_count)),
    ]
    if threshold is not None:
        parts.append(("Threshold", _format_metric(threshold)))
    cells = []
    for label, value in parts:
        cells.append(
            "<span style='display:inline-block;min-width:150px;padding-right:14px;'>"
            f"<span style='display:block;font-size:11px;color:#4b5563;'>{html.escape(str(label))}</span>"
            f"<b style='font-size:15px;color:#3B7DD8;'>{html.escape(str(value))}</b>"
            "</span>"
        )
    return "".join(cells)


def plot_spike_wavelength_summary_figure(spike_df, correction_df=None, metadata=None):
    if spike_df is None or len(spike_df) == 0:
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(
            0.5,
            0.58,
            "Despiking summary - no spikes detected",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#111827",
        )
        ax.text(
            0.5,
            0.42,
            "No detected or modified spikes are available for the current threshold.",
            ha="center",
            va="center",
            fontsize=10,
            color="#4b5563",
        )
        fig.tight_layout()
        return fig

    summary = summarize_spike_wavelengths(spike_df)
    wavelengths = summary["worst_wavelength_nm"].to_numpy(dtype=float)
    wavelength_labels = [f"{wavelength:g}" for wavelength in wavelengths]
    x_positions = np.arange(len(wavelengths), dtype=float)
    counts = summary["n_spikes"].to_numpy(dtype=float)
    mean_scores = summary["mean_score"].to_numpy(dtype=float)
    max_scores = summary["max_score"].to_numpy(dtype=float)
    bar_width = 0.64

    corrected_count = _spike_correction_count(correction_df)
    affected_count = int(len(summary))
    total_bands = None
    if metadata:
        total_bands = metadata.get("total_bands") or metadata.get("band_count")
    threshold = (metadata or {}).get("parameters", {}).get("threshold") if metadata else None

    with plt.ioff():
        fig, (header_ax, ax1) = plt.subplots(
            2,
            1,
            figsize=(12.2, 6.4),
            gridspec_kw={"height_ratios": [0.95, 3.3], "hspace": 0.18},
        )
    fig.patch.set_facecolor("white")
    header_ax.axis("off")
    header_ax.text(
        0.01,
        0.88,
        "Despiking summary - Spike Frequency by Wavelength",
        fontsize=15,
        fontweight="bold",
        color="#111827",
        va="top",
        transform=header_ax.transAxes,
    )
    header_ax.text(
        0.01,
        0.58,
        "Each bar shows how many detected spikes fall at a wavelength; line markers show mean and maximum spike score.",
        fontsize=9.5,
        color="#374151",
        va="top",
        transform=header_ax.transAxes,
    )
    stat_items = [
        ("Total spikes detected", _format_count(len(spike_df))),
        (
            "Affected wavelengths",
            f"{affected_count:,} / {int(total_bands):,}" if total_bands else f"{affected_count:,}",
        ),
        ("Max spikes at one wavelength", _format_count(np.max(counts))),
        ("Median spikes per affected wavelength", _format_metric(np.median(counts), digits=4)),
        ("Modified/corrected records", _format_count(corrected_count)),
    ]
    stat_x_positions = np.linspace(0.02, 0.84, len(stat_items))
    for x_pos, (label, value) in zip(stat_x_positions, stat_items):
        header_ax.text(x_pos, 0.22, label, fontsize=8.5, color="#374151", transform=header_ax.transAxes)
        header_ax.text(x_pos, 0.02, value, fontsize=13, fontweight="bold", color="#3B7DD8", transform=header_ax.transAxes)

    ax1.bar(
        x_positions,
        counts,
        width=bar_width,
        color="#3B7DD8",
        alpha=0.88,
        edgecolor="#2E4A8C",
        linewidth=0.45,
        label="Number of detected spikes",
    )
    ax1.set_ylabel("Spike count")
    _style_spike_axes(ax1)

    ax2 = ax1.twinx()
    ax2.plot(x_positions, mean_scores, color="#2f7d6a", marker="o", markersize=3.2, linewidth=1.45, label="Mean spike score")
    ax2.plot(x_positions, max_scores, color="#d62728", marker="o", markersize=3.0, linewidth=1.2, alpha=0.9, label="Maximum spike score")
    ax2.set_ylabel("Spike score")
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(colors="#172033", labelsize=9)
    ax2.yaxis.label.set_color("#172033")
    ax1.set_xlabel("Affected wavelength (nm)")
    ax1.set_xlim(-0.65, max(len(wavelengths) - 0.35, 0.65))

    if len(wavelength_labels) > 18:
        tick_step = max(1, int(np.ceil(len(wavelength_labels) / 18)))
        tick_idx = np.arange(0, len(wavelength_labels), tick_step, dtype=int)
        if tick_idx[-1] != len(wavelength_labels) - 1:
            tick_idx = np.append(tick_idx, len(wavelength_labels) - 1)
        ax1.set_xticks(x_positions[tick_idx])
        ax1.set_xticklabels([wavelength_labels[idx] for idx in tick_idx])
    else:
        ax1.set_xticks(x_positions)
        ax1.set_xticklabels(wavelength_labels)
    if len(wavelength_labels) > 10:
        ax1.tick_params(axis="x", rotation=35)
    else:
        ax1.tick_params(axis="x", rotation=0)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.5,
    )

    fig.subplots_adjust(left=0.075, right=0.925, top=0.94, bottom=0.15, hspace=0.24)
    return fig


def plot_spike_row_summary_figure(spike_df, analysis_mask=None, metadata=None):
    if spike_df is None or len(spike_df) == 0:
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(
            0.5,
            0.58,
            "Spikes by image row - no spikes detected",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#111827",
        )
        ax.text(
            0.5,
            0.42,
            "No detected spikes are available for the current threshold.",
            ha="center",
            va="center",
            fontsize=10,
            color="#4b5563",
        )
        fig.tight_layout()
        return fig

    if "row" not in spike_df.columns:
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(
            0.5,
            0.55,
            "Spikes by image row unavailable",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#111827",
        )
        ax.text(
            0.5,
            0.40,
            "Detected spike records do not include a row/y-coordinate column.",
            ha="center",
            va="center",
            fontsize=10,
            color="#4b5563",
        )
        fig.tight_layout()
        return fig

    rows = spike_df["row"].to_numpy(dtype=int, copy=False)
    if analysis_mask is not None:
        row_count = int(np.asarray(analysis_mask).shape[0])
    else:
        row_count = int(rows.max()) + 1 if len(rows) else 0
    row_count = max(row_count, int(rows.max()) + 1 if len(rows) else 0)
    row_indices = np.arange(row_count, dtype=int)
    counts = np.bincount(rows, minlength=row_count).astype(float)
    max_row = int(row_indices[int(np.argmax(counts))]) if len(counts) else 0
    max_count = int(np.max(counts)) if len(counts) else 0
    affected_rows = int(np.count_nonzero(counts))
    threshold = (metadata or {}).get("parameters", {}).get("threshold") if metadata else None

    with plt.ioff():
        fig, (header_ax, ax) = plt.subplots(
            2,
            1,
            figsize=(12.2, 5.8),
            gridspec_kw={"height_ratios": [0.85, 3.2], "hspace": 0.16},
        )
    fig.patch.set_facecolor("white")
    header_ax.axis("off")
    header_ax.text(
        0.01,
        0.88,
        "Spikes by image row",
        fontsize=15,
        fontweight="bold",
        color="#111827",
        va="top",
        transform=header_ax.transAxes,
    )
    header_ax.text(
        0.01,
        0.56,
        "Each bar counts detected spikes whose pixel y-coordinate falls on that image row.",
        fontsize=9.5,
        color="#374151",
        va="top",
        transform=header_ax.transAxes,
    )
    stat_items = [
        ("Total spikes detected", _format_count(len(spike_df))),
        ("Rows with spikes", _format_count(affected_rows)),
        ("Peak row", _format_count(max_row)),
        ("Spikes on peak row", _format_count(max_count)),
    ]
    if threshold is not None:
        stat_items.append(("Threshold", _format_metric(threshold)))
    stat_x_positions = np.linspace(0.02, 0.84, len(stat_items))
    for x_pos, (label, value) in zip(stat_x_positions, stat_items):
        header_ax.text(x_pos, 0.22, label, fontsize=8.5, color="#374151", transform=header_ax.transAxes)
        header_ax.text(x_pos, 0.02, value, fontsize=13, fontweight="bold", color="#3B7DD8", transform=header_ax.transAxes)

    ax.bar(
        row_indices,
        counts,
        width=1.0,
        color="#3B7DD8",
        alpha=0.88,
        edgecolor="#2E4A8C",
        linewidth=0.25,
        label="Detected spikes",
    )
    if max_count > 0:
        ax.axvline(max_row, color="#d62728", linewidth=1.2, linestyle="--", label=f"Peak row {max_row}")
    ax.set_xlabel("Row index / y-coordinate")
    ax.set_ylabel("Spike count")
    ax.set_xlim(-0.5, max(row_count - 0.5, 0.5))
    _style_spike_axes(ax)
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.075, right=0.965, top=0.94, bottom=0.14, hspace=0.20)
    return fig


def plot_rows_vs_dominant_wavelength_figure(spike_df, analysis_mask=None):
    profile = build_row_defect_profile(spike_df, analysis_mask=analysis_mask)
    if profile.empty:
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.5, 0.55, "Rows vs dominant wavelength unavailable", ha="center", va="center")
        ax.text(0.5, 0.42, "No detected spike records are available.", ha="center", va="center", color="#4b5563")
        fig.tight_layout()
        return fig

    ordered = profile.sort_values("Row").reset_index(drop=True)
    counts = ordered["Total spikes"].to_numpy(dtype=float)
    sizes = 36.0 + 240.0 * (counts / max(float(np.nanmax(counts)), 1.0))
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(11.8, 5.6))
    scatter = ax.scatter(
        ordered["Row"].to_numpy(dtype=float),
        ordered["Dominant wavelength"].to_numpy(dtype=float),
        s=sizes,
        c=ordered["Mean spike score"].to_numpy(dtype=float),
        cmap=LinearSegmentedColormap.from_list("despike_score", ["#D5F5E3", "#0E7C7B", "#C0392B"]),
        alpha=0.82,
        edgecolors="#172033",
        linewidths=0.35,
    )
    ax.set_title("Rows vs dominant wavelength")
    ax.set_xlabel("Row index / y-coordinate")
    ax.set_ylabel("Dominant wavelength (nm)")
    _style_spike_axes(ax)
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.82)
    cbar.set_label("Mean spike score")
    fig.tight_layout()
    return fig


def plot_row_defect_severity_figure(spike_df, analysis_mask=None):
    profile = build_row_defect_profile(spike_df, analysis_mask=analysis_mask)
    if profile.empty:
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.5, 0.55, "Row defect severity unavailable", ha="center", va="center")
        ax.text(0.5, 0.42, "No detected spike records are available.", ha="center", va="center", color="#4b5563")
        fig.tight_layout()
        return fig

    ordered = profile.sort_values("Row").reset_index(drop=True)
    rows = ordered["Row"].to_numpy(dtype=float)
    mean_scores = ordered["Mean spike score"].to_numpy(dtype=float)
    affected = ordered["% affected pixels"].to_numpy(dtype=float)
    with plt.ioff():
        fig, ax1 = plt.subplots(figsize=(11.8, 5.6))
    ax1.plot(rows, mean_scores, color="#d62728", marker="o", markersize=4.0, linewidth=1.5, label="Mean spike score")
    ax1.set_title("Row defect severity")
    ax1.set_xlabel("Row index / y-coordinate")
    ax1.set_ylabel("Mean spike score")
    _style_spike_axes(ax1)

    ax2 = ax1.twinx()
    ax2.fill_between(rows, affected, color="#3B7DD8", alpha=0.18, label="% affected pixels")
    ax2.plot(rows, affected, color="#3B7DD8", linewidth=1.1, alpha=0.72)
    ax2.set_ylabel("% affected pixels")
    ax2.set_ylim(0, max(100.0, float(np.nanmax(affected)) * 1.08 if len(affected) else 100.0))
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(colors="#172033", labelsize=9)
    ax2.yaxis.label.set_color("#172033")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    return fig


def plot_ordered_row_wavelength_heatmap_figure(spike_df, *, top_rows=40, top_wavelengths=40, value="count"):
    matrix = build_row_wavelength_matrix(
        spike_df,
        value=value,
        top_rows=top_rows,
        top_wavelengths=top_wavelengths,
    )
    if matrix.empty:
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.5, 0.55, "Ordered row-wavelength heatmap unavailable", ha="center", va="center")
        ax.text(0.5, 0.42, "No detected spike records are available.", ha="center", va="center", color="#4b5563")
        fig.tight_layout()
        return fig

    values = matrix.to_numpy(dtype=float)
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(12.2, 6.2))
    im = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap=_structured_heatmap_cmap(),
        vmin=0,
        vmax=max(float(np.nanmax(values)), 1.0),
    )
    ax.set_title("Ordered row-wavelength heatmap")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Row index / y-coordinate")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([str(int(row)) for row in matrix.index])
    labels = [f"{float(wavelength):g}" for wavelength in matrix.columns]
    if len(labels) > 18:
        step = max(1, int(np.ceil(len(labels) / 18)))
        tick_positions = np.arange(0, len(labels), step, dtype=int)
        if tick_positions[-1] != len(labels) - 1:
            tick_positions = np.append(tick_positions, len(labels) - 1)
    else:
        tick_positions = np.arange(len(labels), dtype=int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([labels[idx] for idx in tick_positions], rotation=35, ha="right")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Spike count" if value == "count" else "Mean spike score")
    fig.tight_layout()
    return fig


def plot_representative_spike_spectra_figure(waves, cube_original, spike_df, cube_corrected=None, top_n=3, excluded_wavelength_ranges=None):
    if spike_df is None or len(spike_df) == 0:
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No spikes detected", ha="center", va="center")
        fig.tight_layout()
        return fig

    chosen = spike_df.sort_values("max_spike_score", ascending=False).head(max(1, top_n)).reset_index(drop=True)
    with plt.ioff():
        fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 3.6 * len(chosen)), sharex=True)
    if len(chosen) == 1:
        axes = [axes]

    for ax, (_, rec) in zip(axes, chosen.iterrows()):
        row = int(rec["row"])
        col = int(rec["col"])
        band = int(rec["worst_band_index"])
        wavelength = float(rec["worst_wavelength_nm"])
        score = float(rec["max_spike_score"])
        original = cube_original[:, row, col]
        ax.plot(waves, original, linewidth=1.6, color="black", label="Original")
        ax.scatter([wavelength], [original[band]], color="#d62728", s=35, zorder=3)
        ax.axvline(wavelength, linestyle="--", linewidth=1.2, color="#d62728")
        if cube_corrected is not None:
            corrected = cube_corrected[:, row, col]
            ax.plot(waves, corrected, linewidth=1.4, color="#2ca02c", label="Corrected")
        shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
        ax.set_ylabel("Counts (DN)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
        ax.set_title(f"Pixel ({row}, {col}) | {wavelength:.2f} nm | score {score:.2f}")
    axes[-1].set_xlabel("Wavelength (nm)")
    fig.tight_layout()
    return fig


def plot_original_corrected_comparison(
    waves,
    facade_spectra,
    facade_spectra_corrected,
    display_mode="mean",
    excluded_wavelength_ranges=None,
):
    orig_min = facade_spectra.min(axis=1)
    orig_max = facade_spectra.max(axis=1)
    orig_mean = facade_spectra.mean(axis=1)
    orig_mode = compute_mode_spectrum(facade_spectra)
    corr_min = facade_spectra_corrected.min(axis=1)
    corr_max = facade_spectra_corrected.max(axis=1)
    corr_mean = facade_spectra_corrected.mean(axis=1)
    corr_mode = compute_mode_spectrum(facade_spectra_corrected)

    with plt.ioff():
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    axes[0].fill_between(waves, orig_min, orig_max, alpha=0.25, label="Min-max range")
    plot_mean_mode_curves(
        axes[0], waves, "Original selection", orig_mean, orig_mode,
        base_color="black", display_mode=display_mode,
    )
    shade_excluded_wavelength_ranges(axes[0], waves, excluded_wavelength_ranges)
    axes[0].set_title("Original facade spectra")
    axes[0].set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Counts (DN)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].fill_between(waves, corr_min, corr_max, alpha=0.25, label="Min-max range")
    plot_mean_mode_curves(
        axes[1], waves, "Despiked selection", corr_mean, corr_mode,
        base_color="black", display_mode=display_mode,
    )
    shade_excluded_wavelength_ranges(axes[1], waves, excluded_wavelength_ranges)
    axes[1].set_title("Corrected facade spectra")
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    return fig


__all__ = [
    "make_spike_map",
    "plot_detected_spike_map",
    "plot_detected_spike_map_figure",
    "plot_cube_spectral_envelope",
    "plot_original_corrected_comparison",
    "plot_ordered_row_wavelength_heatmap_figure",
    "plot_representative_spike_spectra_figure",
    "plot_row_defect_severity_figure",
    "plot_rows_vs_dominant_wavelength_figure",
    "plot_spectral_envelope",
    "plot_spike_row_summary_figure",
    "plot_spike_wavelength_summary_figure",
    "summarize_spike_wavelengths",
]
