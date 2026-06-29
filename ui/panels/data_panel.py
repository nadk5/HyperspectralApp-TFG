"""Data loading panel builders."""

from ._shared import hbox, html, panel_header, toolbox_panel, vbox


def build_load_tab(
    source_mode,
    load_controls_out,
    load_btn,
    *,
    excluded_wavelength_ranges_text=None,
    apply_wavelength_exclusions_btn=None,
    clear_wavelength_exclusions_btn=None,
    wavelength_exclusions_status_html=None,
    context=None,
):
    exclusion_widgets = []
    if excluded_wavelength_ranges_text is not None:
        exclusion_widgets.extend([
            html("<b>Excluded wavelength ranges</b>"),
            excluded_wavelength_ranges_text,
        ])
        buttons = [
            widget for widget in (apply_wavelength_exclusions_btn, clear_wavelength_exclusions_btn)
            if widget is not None
        ]
        if buttons:
            exclusion_widgets.append(hbox(buttons))
        if wavelength_exclusions_status_html is not None:
            exclusion_widgets.append(wavelength_exclusions_status_html)
    return toolbox_panel([
        panel_header(
            "Data",
            "Open a raw dataset folder to start a new workflow, or choose a saved project to continue previous work.",
        ),
        vbox([
            source_mode,
            load_controls_out,
        ], gap="8px"),
        hbox([load_btn]),
        *exclusion_widgets,
    ])


def render_load_controls(
    *,
    output,
    source_mode,
    raw_path_text,
    browser_dir_text,
    refresh_folders_btn,
    raw_folder_select,
    go_up_btn,
    go_into_btn,
    use_folder_btn,
    load_btn,
    project_dd,
    mask_dd,
):
    """Render source-specific data controls without mutating app state."""
    with output:
        from IPython.display import clear_output, display

        clear_output(wait=True)
        if source_mode.value == "new_raw":
            load_btn.description = "Load raw dataset"
            display(vbox([
                hbox([browser_dir_text, refresh_folders_btn]),
                raw_folder_select,
                hbox([go_up_btn, go_into_btn, use_folder_btn]),
                raw_path_text,
            ], gap="8px"))
        else:
            load_btn.description = "Open project"
            display(vbox([
                project_dd,
            ], gap="8px"))


__all__ = ["build_load_tab", "render_load_controls"]
