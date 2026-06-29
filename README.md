# HyperspectralApp

A Jupyter-based interactive application for hyperspectral image analysis of urban building facades. Built for research use as part of a thesis on hyperspectral imaging for facade inspection and material classification.

## What It Does

The app provides an end-to-end workflow for analyzing ENVI-format hyperspectral cubes:

1. **Load** — browse and load raw hyperspectral datasets (`.hdr` / binary pairs)
2. **Mask** — draw or load region-of-interest masks over facade areas
3. **Preprocess** — despike spectra, apply spectral corrections, review statistics
4. **Cluster** — run K-Means / MiniBatch K-Means on masked pixels
5. **Analyze** — compute spectral metrics, indices, and comparative plots
6. **Report** — export results as PDF bundles with figures, tables, and metadata

Everything runs inside a single Jupyter notebook cell. State is managed centrally, projects are persisted to disk, and results can be re-opened for review without rerunning the analysis.

## Quick Start

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd HyperspectralApp

# 2. Create the environment (choose one)
conda env create -f environment.yml
conda activate hsi-app

# OR with pip
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter lab HyperspectralApp.ipynb
```

Then run the single notebook cell. The UI renders inline.

## Requirements

- Python 3.10+
- Jupyter Lab or Jupyter Notebook with `ipywidgets` and `ipympl` enabled
- See `requirements.txt` / `environment.yml` for full dependency list

GPU is optional but speeds up torch-based operations if available.

## Project Folder Structure

```
projects/
  <project-name>/
    project.json          ← project manifest
    masks/
      <mask-name>/
        mask.npy          ← binary mask array
        metadata.json
    clusters/
      <run-id>/
        labels.npy
        centroids.npy
        metadata.json
    despike/
      latest_spikes.csv
      latest_metadata.json
    analyses/
      <run-id>/
        figures/
        tables/
        report.pdf
        metadata.json
```

Projects are created automatically when you save your first mask. See `config/sample_project_config.json` for the manifest format.

## Data Format

The app reads **ENVI BSQ/BIL/BIP hyperspectral cubes** — a header file (`.hdr`) paired with a binary data file. The header must contain `samples`, `lines`, `bands`, and a `wavelength` list.

Place your data under `data/` or configure a custom path in the notebook launch call:

```python
display(build_app(
    project_root="./projects",
    raw_browser_root="./data"
))
```

## Module Map

```
app_ui.py              ← notebook entry point (build_app)
app/                   ← state, workflow orchestration, selectors
core/                  ← shared constants, typed models, state snapshot
controllers/           ← UI event handlers, panel coordination
ui/                    ← widgets, panels, layout, presenters
preprocess/            ← despiking, spectral statistics
masks/                 ← mask editor, geometry, active mask loading
clustering/            ← K-Means algorithms, cluster service, naming
analysis/              ← spectral metrics, runners, registry, plots
visualization/         ← false-color, spectra, cluster, mask figures
storage/               ← project, mask, cluster, despike, analysis stores
reporting/             ← PDF export, figure layout, bundle packaging
hyperspectral_io.py    ← ENVI header and binary data reader
```

See `ARCHITECTURE_DIAGRAM.md` for a full Mermaid flowchart of module dependencies.

## Configuration

Key parameters for `build_app()`:

| Parameter | Default | Description |
|---|---|---|
| `project_root` | `"./projects"` | Where project folders are saved |
| `raw_browser_root` | `"/projects/.../data"` | Root path for the raw data file browser |

See `config/sample_project_config.json` for the project manifest schema, and `config/sample_launch_config.json` for a self-documenting launch config template.

## Smoke Tests

```bash
python tools/smoke_checks.py
```

See `SMOKE_TESTS.md` for the full test checklist.

## Citation / Context

This tool was developed as part of a thesis at NYU on hyperspectral imaging for urban building facade inspection. If you use or adapt this code, please cite accordingly.

## License

For academic and research use. Contact the author for other uses.
