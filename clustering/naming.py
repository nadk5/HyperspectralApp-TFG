"""Cluster naming and categorical color assignment."""

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex


CLUSTER_COLOR_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1",
    "#9c755f", "#edc948", "#76b7b2", "#ff9da7", "#bab0ab",
]


def get_cluster_palette_color(index):
    if index < len(CLUSTER_COLOR_PALETTE):
        return CLUSTER_COLOR_PALETTE[index]
    return to_hex(plt.get_cmap("hsv")((index % 32) / 32.0))


def initial_cluster_name(index):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if index < len(letters):
        return letters[index]
    return f"C{index + 1}"


def refined_cluster_name(parent_name, index):
    if len(parent_name) == 1 and parent_name.isalpha():
        return f"{parent_name}{index + 1}"
    return f"{parent_name}.{index + 1}"


def subset_recluster_name(session, index):
    return f"R{int(session)}_{index + 1}"


def assign_available_colors(cluster_state, new_cluster_ids, reusable_source_ids=None):
    """Assign distinct categorical colors while avoiding colors still active."""
    from .service import get_active_cluster_ids, get_cluster_color

    reusable_source_ids = set(int(v) for v in (reusable_source_ids or []))
    new_cluster_id_set = set(int(v) for v in new_cluster_ids)
    active_kept_ids = [
        cid for cid in get_active_cluster_ids(cluster_state)
        if cid not in reusable_source_ids and cid not in new_cluster_id_set
    ]
    used_colors = {get_cluster_color(cid, cluster_state) for cid in active_kept_ids}
    available = [color for color in CLUSTER_COLOR_PALETTE if color not in used_colors]
    color_map = {}
    for idx, cluster_id in enumerate([int(v) for v in new_cluster_ids]):
        if idx < len(available):
            color_map[cluster_id] = available[idx]
        else:
            color_map[cluster_id] = get_cluster_palette_color(len(used_colors) + idx)
    return color_map


__all__ = [
    "CLUSTER_COLOR_PALETTE",
    "assign_available_colors",
    "get_cluster_palette_color",
    "initial_cluster_name",
    "refined_cluster_name",
    "subset_recluster_name",
]
