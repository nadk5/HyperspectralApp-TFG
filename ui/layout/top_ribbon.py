"""Ribbon-style top command surface for the notebook UI."""

from __future__ import annotations

import html as html_lib

import ipywidgets as widgets


WORKFLOW_TOOLS = [
    ("data", "Data", "database"),
    ("mask", "Masks", "crop"),
    ("despiking", "Despiking", "magic"),
    ("clustering", "Clustering", "sitemap"),
    ("spectral_cleanup", "Spectral Cleanup", "filter"),
    ("analysis", "Analysis", "bar-chart"),
    ("results", "Results", "table"),
]


def _escape(value) -> str:
    return html_lib.escape(str(value))


def build_top_ribbon(
    *,
    selected_tool,
    selected_primary_tab,
    disabled_tools=None,
    inspector_open=False,
    inspector_pinned=False,
    on_primary_tab_selected=None,
    on_tool_selected=None,
    on_inspector_toggled=None,
    on_inspector_pin_toggled=None,
    project_name=None,
    project_unsaved=False,
    on_save_project=None,
):
    """Build a compact ribbon with workflow categories in the primary tab row."""
    disabled_tools = set(disabled_tools or [])
    selected_primary_tab = selected_primary_tab or "Home"

    primary_tabs = ["Home", "Data", "Masks", "Despiking", "Clustering", "Spectral Cleanup", "Analysis", "Results", "View", "Help"]
    workflow_tab_to_tool = {
        "Data": "data",
        "Masks": "mask",
        "Despiking": "despiking",
        "Clustering": "clustering",
        "Spectral Cleanup": "spectral_cleanup",
        "Analysis": "analysis",
        "Results": "results",
    }
    tab_buttons = []
    for label in primary_tabs:
        active = label == selected_primary_tab
        tool_id = workflow_tab_to_tool.get(label)
        button = widgets.Button(
            description=label,
            button_style="primary" if active else "",
            disabled=tool_id in disabled_tools if tool_id is not None else False,
            layout=widgets.Layout(width="130px", height="32px"),
        )

        def _on_tab_click(_, tab_label=label):
            if on_primary_tab_selected is not None:
                on_primary_tab_selected(tab_label)

        button.on_click(_on_tab_click)
        tab_buttons.append(button)

    if project_unsaved:
        project_label = "Unsaved"
        project_style = "border:1px solid #e2b93b;background:#fff8dc;"
    else:
        project_label = project_name or "None"
        project_style = "border:1px solid #cfd8dc;background:#f6f9fb;"
    project_html = widgets.HTML(
        "<div style='font-size:14px;color:#34474f;text-align:right;font-weight:700;"
        "min-width:0;max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;'"
        f" title='Project: {_escape('Unsaved project' if project_unsaved else project_label)}'>"
        f"<span style='display:block;min-width:0;overflow:hidden;text-overflow:ellipsis;"
        f"white-space:nowrap;padding:4px 8px;border-radius:6px;{project_style}'>"
        f"<b>Project:</b> {_escape(project_label)}</span>"
        "</div>",
        layout=widgets.Layout(flex="0 1 180px", min_width="104px"),
    )
    project_widgets = [project_html]
    if project_unsaved:
        project_name_text = widgets.Text(
            placeholder="Project name",
            layout=widgets.Layout(width="160px", min_width="120px", flex="1 1 150px"),
        )
        project_warning = widgets.HTML(
            "",
            layout=widgets.Layout(width="100%", flex="1 0 100%"),
        )
        project_save_btn = widgets.Button(
            description="Save Project",
            button_style="success",
            icon="save",
            layout=widgets.Layout(width="118px", height="32px", flex="0 0 118px"),
            tooltip="Save the current session as a project",
        )
        if on_save_project is not None:
            def _on_save_project(_):
                candidate_name = project_name_text.value.strip()
                if candidate_name == "":
                    project_warning.value = (
                        "<div style='font-size:12px;color:#8a5a00;text-align:right;'>"
                        "Enter a project name before saving."
                        "</div>"
                    )
                    return
                project_warning.value = ""
                on_save_project(candidate_name)

            project_save_btn.on_click(_on_save_project)
        project_widgets.extend([project_name_text, project_save_btn, project_warning])

    return widgets.VBox(
        [
            widgets.HBox(
                [
                    widgets.HTML(
                        "<div style='font-size:17px;font-weight:900;color:#1f2d35;"
                        "padding:6px 14px 6px 2px;white-space:nowrap;'>Hyperspectral App</div>"
                    ),
                    widgets.HBox(
                        tab_buttons,
                        layout=widgets.Layout(
                            gap="2px",
                            overflow_x="auto",
                            flex="1 1 420px",
                            min_width="220px",
                        ),
                    ),
                    widgets.HBox(
                        project_widgets,
                        layout=widgets.Layout(
                            margin="0 0 0 auto",
                            gap="8px",
                            align_items="center",
                            justify_content="flex-end",
                            flex_flow="row wrap",
                            flex="0 1 460px",
                            min_width="220px",
                        ),
                    ),
                ],
                layout=widgets.Layout(
                    align_items="center",
                    width="100%",
                    gap="6px",
                    flex_flow="row wrap",
                ),
            ),
        ],
        layout=widgets.Layout(
            width="100%",
            border="1px solid #cfd8dc",
        ),
    )


__all__ = ["WORKFLOW_TOOLS", "build_top_ribbon"]
