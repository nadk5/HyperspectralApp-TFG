"""Cluster visualization helpers."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Patch

from .spectra import plot_mean_mode_curves
from .style import categorical_color
from .masks import apply_mask_zoom
from preprocess.wavelength_exclusions import shade_excluded_wavelength_ranges


def make_cluster_cmap(cluster_colors, *, alpha=0.8):
    colors = [emphasize_cluster_color(color, alpha=float(alpha)) for color in cluster_colors]
    colors = np.vstack([np.array([[0.0, 0.0, 0.0, 0.0]]), np.asarray(colors)])
    return ListedColormap(colors)


def emphasize_cluster_color(color, alpha=0.8):
    rgba = np.array(to_rgba(color), dtype=float)
    rgba[:3] = np.clip(rgba[:3] * 0.82 + 0.18, 0.0, 1.0)
    rgba[3] = float(alpha)
    return tuple(rgba.tolist())


def build_visible_cluster_display_map(cluster_label_map, visible_cluster_ids):
    label_map = np.asarray(cluster_label_map)
    display_map = np.zeros_like(label_map, dtype=int)
    cluster_to_display = {}
    for display_id, cluster_id in enumerate([int(v) for v in visible_cluster_ids], start=1):
        cluster_to_display[int(cluster_id)] = display_id
        display_map[label_map == int(cluster_id)] = display_id
    return display_map, cluster_to_display


def default_cluster_colors(n_clusters):
    return [categorical_color(idx) for idx in range(int(n_clusters))]


def render_cluster_overlay_on_axis(
    ax,
    false_rgb,
    display_map,
    *,
    cluster_names=None,
    cluster_colors=None,
    overlay_alpha=0.8,
    title="ROI spectral clusters",
    legend_title="Clusters",
    outline_mask=None,
):
    display_map = np.asarray(display_map)
    n_clusters = int(np.nanmax(display_map)) if display_map.size and np.isfinite(display_map).any() else 0
    if cluster_colors is None:
        cluster_colors = default_cluster_colors(max(n_clusters, 1))
    cmap = make_cluster_cmap(cluster_colors, alpha=float(overlay_alpha))
    cmap.set_bad((0.0, 0.0, 0.0, 0.0))
    display_colors = [emphasize_cluster_color(color, alpha=float(overlay_alpha)) for color in cluster_colors]

    ax.imshow(false_rgb, interpolation="nearest")
    ax.imshow(
        display_map,
        cmap=cmap,
        alpha=1.0,
        vmin=0,
        vmax=max(n_clusters, 1),
        interpolation="nearest",
    )
    ax.set_title(title)
    ax.axis("off")
    
    legend_handles = []
    names = cluster_names or [f"Cluster {idx}" for idx in range(1, n_clusters + 1)]
    for idx in range(n_clusters):
        label = names[idx] if idx < len(names) else f"Cluster {idx + 1}"
        color = display_colors[idx] if idx < len(display_colors) else cmap(idx + 1)
        legend_handles.append(Patch(facecolor=color, edgecolor="white", linewidth=0.8, label=label))
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            title=legend_title,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            frameon=True,
            fontsize=8,
            title_fontsize=9,
        )
    return legend_handles


def plot_cluster_overlay_figure(
    false_rgb,
    roi_mask,
    cluster_label_map,
    cluster_names=None,
    selected_clusters=None,
    cluster_colors=None,
    overlay_alpha=0.8,
    figure_size=None,
    full_view=False,
    zoom_margin=10,
):
    roi_mask = np.asarray(roi_mask).astype(bool)
    label_map = np.asarray(cluster_label_map)
    visible_cluster_ids = [int(v) for v in (selected_clusters or [])]
    display_map, _ = build_visible_cluster_display_map(label_map, visible_cluster_ids)

    with plt.ioff():
        fig, ax = plt.subplots(figsize=figure_size or (8, 8))
    names = cluster_names or [f"Cluster {cluster_id}" for cluster_id in visible_cluster_ids]
    # Keep the optional outline tied to the source ROI only. Results/PDF cluster overlays
    # reuse this renderer without an outline so cluster-region borders cannot reappear.
    legend_handles = render_cluster_overlay_on_axis(
        ax,
        false_rgb,
        display_map,
        cluster_names=names,
        cluster_colors=cluster_colors,
        overlay_alpha=overlay_alpha,
        title="ROI spectral clusters",
        legend_title="Clusters",
        outline_mask=None,
    )
    if not full_view:
        apply_mask_zoom(ax, roi_mask, margin=zoom_margin)

    if legend_handles:
        fig.subplots_adjust(right=0.80)
    else:
        fig.tight_layout()
    return fig


def plot_cluster_mean_spectra_figure(
    waves,
    cluster_mean_spectra,
    cluster_names=None,
    cluster_colors=None,
    cluster_mode_spectra=None,
    display_mode="mean",
    excluded_wavelength_ranges=None,
):
    spectra = np.asarray(cluster_mean_spectra)
    mode_spectra = None if cluster_mode_spectra is None else np.asarray(cluster_mode_spectra)
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(10, 5))
    for cluster_id, mean_spectrum in enumerate(spectra):
        name = cluster_names[cluster_id] if cluster_names and cluster_id < len(cluster_names) else f"Cluster {cluster_id + 1}"
        color = cluster_colors[cluster_id] if cluster_colors and cluster_id < len(cluster_colors) else categorical_color(cluster_id)
        mode_spectrum = mode_spectra[cluster_id] if mode_spectra is not None and cluster_id < len(mode_spectra) else None
        plot_mean_mode_curves(
            ax,
            waves,
            name,
            mean_spectrum,
            mode_spectrum,
            base_color=color,
            display_mode=display_mode,
        )
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_title("Mean/mode spectrum by ROI cluster")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Counts (DN)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
