"""Shared widget helpers for panel builders."""

import ipywidgets as widgets


def vbox(children, gap="10px"):
    return widgets.VBox(list(children), layout=widgets.Layout(gap=gap))


def hbox(children):
    return widgets.HBox(list(children))


def html(value):
    return widgets.HTML(value)


def toolbox_panel(children):
    """Visible top-level container for one toolbox panel."""
    return widgets.VBox(
        list(children),
        layout=widgets.Layout(
            gap="8px",
            border="1px solid #d6e2df",
            padding="10px",
            margin="4px 0",
        ),
    )


def panel_header(title, help_text):
    """Panel title with a collapsible ? help block. Create once per widget lifecycle so toggle state persists."""
    help_html = widgets.HTML(
        f"<div style='padding:8px 10px;border-radius:6px;background:#f0f7f6;"
        f"border:1px solid #d6e2df;font-size:12px;color:#34474f;line-height:1.5;'>"
        f"{help_text}</div>",
        layout=widgets.Layout(display="none", width="100%"),
    )
    toggle = widgets.ToggleButton(
        value=False,
        description="?",
        tooltip="Show help",
        layout=widgets.Layout(width="26px", height="26px", padding="0", min_width="26px", flex="0 0 26px"),
    )
    toggle.observe(
        lambda change: setattr(help_html.layout, "display", "" if change["new"] else "none"),
        names="value",
    )
    return widgets.VBox(
        [
            widgets.HBox(
                [
                    widgets.HTML(
                        f"<span style='font-weight:700;font-size:13px;color:#1f2d35;'>{title}</span>",
                        layout=widgets.Layout(flex="1 1 auto"),
                    ),
                    toggle,
                ],
                layout=widgets.Layout(align_items="center", width="100%"),
            ),
            help_html,
        ],
        layout=widgets.Layout(gap="4px", width="100%"),
    )


def section_divider():
    """Thin horizontal rule between button groups."""
    return widgets.HTML(
        "<hr style='border:none;border-top:1px solid #d6e2df;margin:2px 0;'>",
        layout=widgets.Layout(width="100%"),
    )


def section_header(text):
    """Compact left-accented section label."""
    return widgets.HTML(
        f"<div style='font-weight:700;font-size:12px;color:#34474f;"
        f"border-left:3px solid #2a8a7a;padding-left:6px;'>{text}</div>",
        layout=widgets.Layout(width="100%"),
    )


def project_recovery_prompt(*, description, project_name_widget, save_project_button):
    return named_action_prompt(
        title="Save project first",
        description=description,
        name_widget=project_name_widget,
        action_button=save_project_button,
    )


def named_action_prompt(*, title, description, name_widget, action_button):
    return vbox(
        [
            html(
                f"<b>{title}</b><br>"
                f"<span style='font-size:12px;color:#555;'>{description}</span>"
            ),
            name_widget,
            action_button,
        ],
        gap="6px",
    )


def stabilization_warning(*, title, message):
    return html(
        "<div style='padding:10px;border:1px solid #e2d7b4;border-radius:8px;background:#fff9e8;'>"
        f"<b>{title}</b><br>"
        f"{message}"
        "</div>"
    )


__all__ = [
    "hbox",
    "html",
    "named_action_prompt",
    "panel_header",
    "project_recovery_prompt",
    "section_divider",
    "section_header",
    "stabilization_warning",
    "toolbox_panel",
    "vbox",
]
