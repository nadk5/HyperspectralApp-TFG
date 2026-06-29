"""PDF report writer for saved analysis bundles."""

import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from app.result_figures import collect_result_figure_entries, resolve_export_figure
from reporting.layout import figure_to_image as _figure_to_image
from reporting.sections import (
    write_cover_page,
    write_curated_sections,
    write_executive_summary_page,
)


def _normalize_figure_key(name):
    text = str(name or "").strip()
    if "__" in text:
        return text.split("__", 1)[0]
    return text


def _figure_asset_registry(bundle):
    registry = {}
    analysis_result = bundle.get("analysis_result") or {}

    for name, path in (analysis_result.get("figure_paths") or {}).items():
        exact_key = str(name)
        base_key = _normalize_figure_key(exact_key)
        registry.setdefault(exact_key, ("path", path))
        registry.setdefault(base_key, ("path", path))

    analysis_figures = analysis_result.get("figures") or {}
    result_entries = collect_result_figure_entries(
        analysis_result=analysis_result,
        analysis_context={
            "source_kind": bundle.get("source_kind"),
            "area_mode": bundle.get("area_mode"),
            "n_regions": bundle.get("n_regions"),
        },
        active_mask=((analysis_result.get("artifacts") or {}).get("analysis_mask")),
        false_rgb=((analysis_result.get("artifacts") or {}).get("false_rgb")),
        spike_df=bundle.get("spike_outlier_df"),
        cube_data=bundle.get("cube_original"),
        corrected_cube_data=bundle.get("cube_corrected"),
        waves=bundle.get("waves"),
        render_outputs=True,
        include_representative_spikes=False,
    )
    for name, item in result_entries:
        figure = resolve_export_figure(item, full_view=False, show_background=False)
        exact_key = str(name)
        base_key = _normalize_figure_key(exact_key)
        if hasattr(figure, "savefig"):
            owned = exact_key not in analysis_figures or hasattr(analysis_figures.get(exact_key), "_hyperspectral_export_figure")
            kind = "owned_figure" if owned else "borrowed_figure"
            registry[exact_key] = (kind, figure)
            registry[base_key] = (kind, figure)

    return registry


def _asset_image(asset):
    kind, value = asset
    if kind == "path":
        if not value or not os.path.exists(value):
            return None
        return plt.imread(value)
    return _figure_to_image(value)


def _close_generated_assets(registry):
    closed = set()
    for kind, value in registry.values():
        if kind == "owned_figure" and id(value) not in closed:
            try:
                plt.close(value)
            except Exception:
                pass
            closed.add(id(value))


def write_pdf_report(bundle, pdf_path, *, debug=False, debug_layout=None):
    if debug_layout is not None:
        debug = bool(debug_layout)
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        write_cover_page(pdf, bundle, debug=debug)
        write_executive_summary_page(pdf, bundle, debug=debug)
        write_curated_sections(
            pdf,
            bundle,
            figure_asset_registry=_figure_asset_registry,
            asset_image=_asset_image,
            close_generated_assets=_close_generated_assets,
            debug=debug,
        )
    return pdf_path


def ensure_pdf_report(bundle, pdf_path, *, debug=False, debug_layout=None):
    if debug_layout is not None:
        debug = bool(debug_layout)
    if pdf_path is None or str(pdf_path).strip() == "":
        raise ValueError("PDF path is empty.")
    return write_pdf_report(bundle, pdf_path, debug=debug)
