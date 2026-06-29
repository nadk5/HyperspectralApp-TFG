"""Corrected cube / despiking persistence helpers."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


def load_saved_run_dataset(project_root, project_name, run_name):
    """Legacy compatibility helper for older ``project/runs`` saved data."""

    run_dir = os.path.join(project_root, project_name, "runs", run_name)

    cube_path = os.path.join(run_dir, "corrected_cube_data.npy")
    waves_path = os.path.join(run_dir, "corrected_cube_waves.npy")
    mask_path = os.path.join(run_dir, "corrected_cube_mask.npy")

    if not os.path.exists(cube_path):
        raise FileNotFoundError(f"Run cube file not found: {cube_path}")
    if not os.path.exists(waves_path):
        raise FileNotFoundError(f"Run wavelength file not found: {waves_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Run mask file not found: {mask_path}")

    cube_data = np.load(cube_path)
    waves = np.load(waves_path)
    full_mask = np.load(mask_path).astype(bool)

    return cube_data, waves, full_mask


def list_runs(project_root, project_name):
    """Legacy compatibility helper for older saved-run browsing."""

    if project_name is None or str(project_name).strip() == "":
        return []

    runs_dir = os.path.join(project_root, project_name, "runs")
    if not os.path.exists(runs_dir):
        return []

    return sorted(name for name in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, name)))


def list_subdirectories(directory):
    if not os.path.exists(directory):
        return []
    return sorted(name for name in os.listdir(directory) if os.path.isdir(os.path.join(directory, name)))


def save_corrected_cube_to_project(
    cube_corrected,
    waves,
    analysis_mask,
    correction_df,
    spike_outlier_df,
    project_root,
    dataset_name,
    mask_name=None,
    save_label="default",
):
    project_dir = os.path.join(project_root, dataset_name)
    mask_folder_name = "full_roi" if mask_name is None else str(mask_name)
    corrections_root = os.path.join(project_dir, "corrections", mask_folder_name)
    os.makedirs(corrections_root, exist_ok=True)

    existing_versions = [
        d
        for d in os.listdir(corrections_root)
        if os.path.isdir(os.path.join(corrections_root, d)) and d.startswith("version_")
    ]

    version_numbers = []
    for name in existing_versions:
        try:
            version_numbers.append(int(name.replace("version_", "")))
        except Exception:
            pass

    next_version = 1 if len(version_numbers) == 0 else max(version_numbers) + 1
    version_name = f"version_{next_version:02d}"
    version_dir = os.path.join(corrections_root, version_name)
    os.makedirs(version_dir, exist_ok=False)

    np.save(os.path.join(version_dir, "corrected_cube_data.npy"), cube_corrected)
    np.save(os.path.join(version_dir, "corrected_cube_waves.npy"), waves)
    np.save(os.path.join(version_dir, "analysis_mask.npy"), np.asarray(analysis_mask).astype(bool))

    correction_df.to_csv(os.path.join(version_dir, "correction_df.csv"), index=False)
    spike_outlier_df.to_csv(os.path.join(version_dir, "spike_outlier_df.csv"), index=False)

    metadata = {
        "dataset_name": dataset_name,
        "mask_name": mask_name if mask_name is not None else "full_roi",
        "save_label": save_label,
        "cube_shape": list(cube_corrected.shape),
        "waves_count": int(len(waves)),
        "n_detected_spikes": int(len(spike_outlier_df)),
        "n_corrected_spikes": int(correction_df["corrected"].sum()) if "corrected" in correction_df.columns else None,
    }

    with open(os.path.join(version_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "version_dir": version_dir,
        "version_name": version_name,
        "mask_folder_name": mask_folder_name,
    }


def list_saved_correction_runs(project_root, project_name):
    project_dir = os.path.join(project_root, project_name)
    corrections_root = os.path.join(project_dir, "corrections")
    if not os.path.exists(corrections_root):
        return []
    runs = []
    for mask_folder in sorted(os.listdir(corrections_root)):
        mask_dir = os.path.join(corrections_root, mask_folder)
        if not os.path.isdir(mask_dir):
            continue
        versions = sorted(
            v
            for v in os.listdir(mask_dir)
            if os.path.isdir(os.path.join(mask_dir, v)) and v.startswith("version_")
        )
        for version in versions:
            runs.append((f"{mask_folder} | {version}", f"{mask_folder}/{version}"))
    return runs


def load_saved_correction_run(project_root, project_name, run_key):
    mask_folder, version = run_key.split("/", 1)
    version_dir = os.path.join(project_root, project_name, "corrections", mask_folder, version)
    cube_data = np.load(os.path.join(version_dir, "corrected_cube_data.npy"))
    waves = np.load(os.path.join(version_dir, "corrected_cube_waves.npy"))
    full_mask = np.load(os.path.join(version_dir, "analysis_mask.npy")).astype(bool)
    metadata = {}
    meta_path = os.path.join(version_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)
    return cube_data, waves, full_mask, metadata, mask_folder, version


def load_saved_correction_run_details(project_root, project_name, run_key):
    cube_data, waves, full_mask, metadata, mask_folder, version = load_saved_correction_run(
        project_root, project_name, run_key
    )
    version_dir = os.path.join(project_root, project_name, "corrections", mask_folder, version)

    spike_outlier_df = None
    spike_path = os.path.join(version_dir, "spike_outlier_df.csv")
    if os.path.exists(spike_path):
        try:
            spike_outlier_df = pd.read_csv(spike_path)
        except pd.errors.EmptyDataError:
            spike_outlier_df = pd.DataFrame()

    correction_df = None
    correction_path = os.path.join(version_dir, "correction_df.csv")
    if os.path.exists(correction_path):
        try:
            correction_df = pd.read_csv(correction_path)
        except pd.errors.EmptyDataError:
            correction_df = pd.DataFrame()

    return cube_data, waves, full_mask, metadata, mask_folder, version, spike_outlier_df, correction_df
