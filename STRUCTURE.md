# Repository Structure

```
HyperspectralApp/
│
├── HyperspectralApp.ipynb      ← Launch the app (single cell: display(build_app()))
├── app_ui.py                   ← Composition root: build_app()
├── hyperspectral_io.py         ← ENVI header + binary data reader
│
├── README.md                   ← Setup and usage guide
├── requirements.txt            ← pip dependencies
├── environment.yml             ← conda environment
├── STRUCTURE.md                ← This file
├── ARCHITECTURE_DIAGRAM.md     ← Mermaid flowchart of module dependencies
├── BACKEND_STRUCTURE.md        ← Narrative architecture description
├── SMOKE_TESTS.md              ← Manual smoke-test checklist
│
├── config/                     ← Sample configuration files
│   ├── sample_project_config.json    ← Project manifest schema example
│   └── sample_launch_config.json    ← build_app() parameter reference
│
├── docs/
│   └── screenshots/            ← UI mockups / demo screenshots
│       ├── 01_app_layout.svg
│       ├── 02_despiking_panel.svg
│       └── 03_cluster_results.svg
│
├── data/                       ← Place raw hyperspectral datasets here
│   └── .gitkeep                    (folder tracked but contents gitignored)
│
├── projects/                   ← Auto-created project output folders
│   └── .gitkeep                    (folder tracked but contents gitignored)
│
├── app/                        ← State, workflow orchestration, selectors
│   ├── state.py
│   ├── workflow.py
│   ├── selectors.py
│   ├── analysis_context.py
│   ├── cluster_workflow.py
│   ├── cleanup_workflow.py
│   ├── data_workflow.py
│   ├── despike_state.py
│   ├── mask_workflow.py
│   ├── recovery.py
│   ├── refresh.py
│   ├── result_figures.py
│   ├── results_workflow.py
│   ├── save_rules.py
│   └── outputs.py
│
├── core/                       ← Constants, typed models, state snapshot
│   ├── constants.py
│   ├── models.py
│   └── state.py
│
├── controllers/                ← UI event handlers, panel coordination
│   ├── data_controller.py
│   ├── mask_controller.py
│   ├── despiking_controller.py
│   ├── clustering_controller.py
│   ├── spectral_cleanup_controller.py
│   ├── analysis_controller.py
│   ├── results_controller.py
│   ├── project_recovery_controller.py
│   ├── workspace_display_controller.py
│   ├── home_controller.py
│   └── app_shell_controller.py
│
├── ui/                         ← ipywidgets UI layer
│   ├── panels/                     ← per-step panel builders
│   ├── widgets/                    ← reusable widget components
│   ├── layout/                     ← shell, ribbon, sidebar, inspector
│   ├── presenters/                 ← result display helpers
│   ├── components/
│   ├── actions.py
│   ├── active_context.py
│   ├── output_manager.py
│   ├── state_transitions.py
│   └── widget_lifecycle.py
│
├── preprocess/                 ← Spectral preprocessing
│   ├── despike.py
│   ├── despike_diagnostics.py
│   ├── despike_statistics_workbook.py
│   └── spectral_stats.py
│
├── masks/                      ← Mask editing, geometry, loading
│   ├── active.py
│   ├── editor.py
│   └── geometry.py
│
├── clustering/                 ← K-Means algorithms and services
│   ├── algorithms.py
│   ├── service.py
│   └── naming.py
│
├── analysis/                   ← Spectral metrics, runners, plots
│   ├── registry.py
│   ├── runners.py
│   ├── metrics.py
│   ├── plots.py
│   └── spectral_cleanup.py
│
├── visualization/              ← Static figure generation
│   └── ...
│
├── storage/                    ← Project, mask, cluster, analysis persistence
│   ├── project_store.py
│   ├── project_paths.py
│   ├── project_assets.py
│   ├── mask_store.py
│   ├── cluster_store.py
│   ├── despike_store.py
│   ├── correction_store.py
│   └── analysis_store.py
│
├── reporting/                  ← PDF export, figures, layout
│   ├── pdf.py
│   ├── bundle.py
│   ├── layout.py
│   ├── sections.py
│   └── files.py
│
├── tests/
│   └── test_despike_parallel.py
│
└── tools/                      ← Developer utilities
    ├── diagnostics.py
    └── smoke_checks.py
```
