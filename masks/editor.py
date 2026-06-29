"""Interactive mask editor widget."""

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output
from matplotlib.widgets import RectangleSelector
from scipy.ndimage import binary_dilation, binary_erosion

from ui.widget_lifecycle import close_widgets
from .geometry import (
    apply_brush,
    apply_geometry_mask,
    polygon_mask_from_vertices,
    rectangle_mask_from_bounds,
)


def get_ui_figure_size(image_shape, base_width=10.0, min_height=3.5, max_height=8.0):
    rows, cols = image_shape[:2]
    if rows <= 0 or cols <= 0:
        return (base_width, min_height)
    height = base_width * (rows / cols)
    height = max(min_height, min(max_height, height))
    return (base_width, height)


def launch_pixel_mask_editor(
    false_rgb,
    initial_mask,
    output_widget,
    controls_output_widget=None,
    apply_callback=None,
    close_callback=None,
    title="Click or drag to edit mask",
    overlay_cmap="Reds",
    default_mode="delete",
    default_tool="brush",
    default_brush=1,
    default_alpha=0.30,
    display_image=None,
    display_step=1,
):
    """Launch an interactive mask editor with brush, rectangle, and polygon tools."""

    edited_mask = initial_mask.copy().astype(bool)
    full_rows, full_cols = edited_mask.shape
    display_image = false_rgb if display_image is None else np.asarray(display_image)
    display_step = max(1, int(display_step))
    image_extent = (-0.5, full_cols - 0.5, full_rows - 0.5, -0.5)

    def to_display_mask(mask):
        mask_array = np.asarray(mask)
        if display_step <= 1:
            return mask_array
        return mask_array[::display_step, ::display_step]

    def display_editor_figure(fig):
        canvas = getattr(fig, "canvas", None)
        if canvas is not None and hasattr(canvas, "layout"):
            height_px = max(360, int(float(fig.get_figheight()) * float(fig.dpi)))
            canvas.layout.width = "100%"
            canvas.layout.height = f"{height_px}px"
            canvas.layout.min_height = f"{height_px}px"
            output_widget.layout.min_height = f"{height_px}px"
            display(canvas)
            return
        display(fig)

    valid_tools = {"brush", "rectangle", "polygon"}
    if default_tool not in valid_tools:
        default_tool = None

    row_layout = widgets.Layout(
        display="flex",
        flex_flow="row wrap",
        align_items="center",
        gap="8px",
        width="100%",
    )
    compact_item_layout = widgets.Layout(width="240px", min_width="180px")
    def button_layout():
        return widgets.Layout(width="auto")
    def tool_button_layout():
        return widgets.Layout(width="112px", min_width="96px")

    tool_dropdown = widgets.Dropdown(
        options=[
            ("Choose drawing tool", None),
            ("Rectangle", "rectangle"),
            ("Polygon", "polygon"),
            ("Brush", "brush"),
        ],
        value=default_tool,
        description="Tool:",
        layout=compact_item_layout,
    )
    mode_dropdown = widgets.Dropdown(
        options=[("Add to mask", "add"), ("Delete from mask", "delete")],
        value=default_mode,
        description="Mode:",
        layout=compact_item_layout,
    )
    brush_slider = widgets.IntSlider(
        value=default_brush,
        min=0,
        max=20,
        step=1,
        description="Brush:",
        layout=compact_item_layout,
    )
    overlay_alpha_slider = widgets.FloatSlider(
        value=default_alpha,
        min=0.0,
        max=1.0,
        step=0.05,
        description="Alpha:",
        layout=compact_item_layout,
    )
    morphology_pixels = widgets.IntSlider(
        value=2,
        min=1,
        max=25,
        step=1,
        description="Pixels:",
        layout=compact_item_layout,
    )

    btn_finish_polygon = widgets.Button(description="Finish polygon", layout=button_layout(), button_style="primary")
    btn_reset_shape = widgets.Button(description="Reset shape", layout=button_layout(), button_style="warning")
    btn_undo = widgets.Button(description="Undo", layout=button_layout())
    btn_shrink = widgets.Button(description="Shrink mask", layout=button_layout())
    btn_expand = widgets.Button(description="Expand mask", layout=button_layout())
    btn_reset = widgets.Button(description="Reset mask", layout=button_layout(), button_style="warning")
    btn_apply = widgets.Button(description="Apply changes", button_style="success", layout=button_layout())
    btn_cancel = widgets.Button(description="Cancel", layout=button_layout(), button_style="info")
    info_html = widgets.HTML(layout=widgets.Layout(width="100%"))
    tool_instruction_html = widgets.HTML(
        "<div style='font-size:12px;color:#3f4f56;'>Choose a drawing tool to start.</div>",
        layout=widgets.Layout(width="100%"),
    )
    tool_hint_html = widgets.HTML(layout=widgets.Layout(width="100%"))
    btn_tool_rectangle = widgets.Button(description="Rectangle", layout=tool_button_layout())
    btn_tool_polygon = widgets.Button(description="Polygon", layout=tool_button_layout())
    btn_tool_brush = widgets.Button(description="Brush", layout=tool_button_layout())

    state = {
        "mouse_down": False,
        "edited_mask": edited_mask,
        "fig": None,
        "ax": None,
        "mask_artist": None,
        "preview_artist": None,
        "polygon_line": None,
        "rectangle_selector": None,
        "polygon_vertices": [],
        "polygon_closed": False,
        "drag_vertex_index": None,
        "pending_rectangle_bounds": None,
        "history": [],
        "cid_press": None,
        "cid_release": None,
        "cid_move": None,
        "cleanup_done": False,
        "empty_preview": np.zeros_like(to_display_mask(edited_mask), dtype=float),
    }

    controls_host = controls_output_widget or output_widget

    def clear_shape_preview():
        state["polygon_vertices"] = []
        state["polygon_closed"] = False
        state["drag_vertex_index"] = None
        state["pending_rectangle_bounds"] = None
        btn_finish_polygon.description = "Close polygon"
        if state["polygon_line"] is not None:
            state["polygon_line"].set_data([], [])
        if state["preview_artist"] is not None:
            state["preview_artist"].set_data(state["empty_preview"])
        rectangle_selector = state.get("rectangle_selector")
        if rectangle_selector is not None and hasattr(rectangle_selector, "set_visible"):
            try:
                rectangle_selector.set_visible(False)
            except Exception:
                pass
        if state["fig"] is not None:
            state["fig"].canvas.draw_idle()

    def update_info(message=None):
        if tool_dropdown.value is None:
            tool_note = ""
            tool_label = "Choose"
        else:
            tool_note = {
                "brush": "Click or drag to paint.",
                "rectangle": "Drag a rectangle, reposition it if needed, then use 'Apply rectangle' to commit it.",
                "polygon": (
                    "Left-click to add vertices, right-click or 'Close polygon' to finish the outline. "
                    "Then drag vertices to adjust and use 'Commit polygon' to add it to the mask."
                ),
            }[tool_dropdown.value]
            tool_label = {"brush": "Brush", "rectangle": "Rectangle", "polygon": "Polygon"}[tool_dropdown.value]
        if message is not None:
            tool_note = message
        mode_label = "Add" if mode_dropdown.value == "add" else "Delete"
        note_html = f"<br>{tool_note}" if tool_note else ""
        info_html.value = (
            "<div style='padding:6px 0 0 0;font-size:12px;color:#3f4f56;'>"
            f"<b>Mask status:</b> {int(state['edited_mask'].sum())} masked pixels"
            f" &nbsp;|&nbsp; <b>Tool:</b> {tool_label}"
            f" &nbsp;|&nbsp; <b>Mode:</b> {mode_label}"
            f" &nbsp;|&nbsp; <b>Undo:</b> {len(state['history'])}"
            f"{note_html}"
            "</div>"
        )

    def push_history_snapshot():
        snapshot = state["edited_mask"].copy()
        history = state["history"]
        if history and np.array_equal(history[-1], snapshot):
            return
        history.append(snapshot)
        if len(history) > 20:
            del history[0]
        btn_undo.disabled = False

    def sync_undo_button():
        btn_undo.disabled = len(state["history"]) == 0

    def refresh_overlay():
        state["mask_artist"].set_data(to_display_mask(state["edited_mask"]))
        state["mask_artist"].set_alpha(overlay_alpha_slider.value)
        update_info()
        state["fig"].canvas.draw_idle()

    def refresh_polygon_preview():
        if state["polygon_line"] is None:
            return
        if state["polygon_vertices"]:
            draw_vertices = list(state["polygon_vertices"])
            if state["polygon_closed"] and len(draw_vertices) >= 3:
                draw_vertices = draw_vertices + [draw_vertices[0]]
            xs, ys = zip(*draw_vertices)
            state["polygon_line"].set_data(xs, ys)
            if state["polygon_closed"] and len(state["polygon_vertices"]) >= 3:
                preview_mask = polygon_mask_from_vertices(state["edited_mask"].shape, state["polygon_vertices"])
                state["preview_artist"].set_data(to_display_mask(preview_mask.astype(float)))
            else:
                state["preview_artist"].set_data(state["empty_preview"])
        else:
            state["polygon_line"].set_data([], [])
            state["preview_artist"].set_data(state["empty_preview"])
        state["fig"].canvas.draw_idle()

    def refresh_rectangle_preview(bounds):
        state["pending_rectangle_bounds"] = tuple(float(v) for v in bounds)
        rectangle_selector = state.get("rectangle_selector")
        if rectangle_selector is not None and hasattr(rectangle_selector, "set_visible"):
            try:
                rectangle_selector.set_visible(True)
            except Exception:
                pass
        if state["fig"] is not None:
            state["fig"].canvas.draw_idle()
        update_info("Rectangle preview updated. Reposition it if needed, then apply the rectangle.")

    def apply_shape_mask(shape_mask):
        push_history_snapshot()
        apply_geometry_mask(state["edited_mask"], shape_mask, mode_dropdown.value)
        clear_shape_preview()
        refresh_overlay()

    def paint_from_event(event):
        if tool_dropdown.value != "brush":
            return
        if event.inaxes != state["ax"]:
            return
        if event.xdata is None or event.ydata is None:
            return

        col = int(round(event.xdata))
        row = int(round(event.ydata))

        if row < 0 or row >= state["edited_mask"].shape[0]:
            return
        if col < 0 or col >= state["edited_mask"].shape[1]:
            return

        apply_brush(
            state["edited_mask"],
            row=row,
            col=col,
            radius=brush_slider.value,
            value=(mode_dropdown.value == "add"),
        )
        refresh_overlay()

    def on_press(event):
        if tool_dropdown.value == "brush":
            if event.inaxes == state["ax"] and event.xdata is not None and event.ydata is not None:
                push_history_snapshot()
            state["mouse_down"] = True
            paint_from_event(event)
            return
        if tool_dropdown.value != "polygon":
            return
        if event.inaxes != state["ax"] or event.xdata is None or event.ydata is None:
            return
        if event.button == 1 and state["polygon_closed"]:
            if not state["polygon_vertices"]:
                return
            distances = [
                (vx - float(event.xdata)) ** 2 + (vy - float(event.ydata)) ** 2
                for vx, vy in state["polygon_vertices"]
            ]
            nearest_idx = int(np.argmin(distances))
            if distances[nearest_idx] <= 25.0:
                state["drag_vertex_index"] = nearest_idx
            return
        if event.button == 1 and not state["polygon_closed"]:
            state["polygon_vertices"].append((float(event.xdata), float(event.ydata)))
            refresh_polygon_preview()
            update_info()
        elif event.button == 3 and not state["polygon_closed"]:
            close_polygon()

    def on_release(event):
        state["mouse_down"] = False
        state["drag_vertex_index"] = None

    def on_move(event):
        if tool_dropdown.value == "brush" and state["mouse_down"]:
            paint_from_event(event)
            return
        if tool_dropdown.value == "polygon" and state["drag_vertex_index"] is not None:
            if event.inaxes != state["ax"] or event.xdata is None or event.ydata is None:
                return
            state["polygon_vertices"][state["drag_vertex_index"]] = (float(event.xdata), float(event.ydata))
            refresh_polygon_preview()

    def on_rectangle_select(eclick, erelease):
        if tool_dropdown.value != "rectangle":
            return
        if None in (eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata):
            return
        refresh_rectangle_preview((
            min(eclick.ydata, erelease.ydata),
            max(eclick.ydata, erelease.ydata),
            min(eclick.xdata, erelease.xdata),
            max(eclick.xdata, erelease.xdata),
        ))

    def on_reset_click(_):
        push_history_snapshot()
        state["edited_mask"][:] = initial_mask
        clear_shape_preview()
        refresh_overlay()

    def apply_morphology(operation):
        push_history_snapshot()
        pixels = int(morphology_pixels.value)
        structure = np.ones((2 * pixels + 1, 2 * pixels + 1), dtype=bool)
        if operation == "shrink":
            state["edited_mask"][:] = binary_erosion(state["edited_mask"], structure=structure)
            update_info(f"Mask shrunk by {pixels} pixels. Apply changes to keep it.")
        elif operation == "expand":
            state["edited_mask"][:] = binary_dilation(state["edited_mask"], structure=structure)
            update_info(f"Mask expanded by {pixels} pixels. Apply changes to keep it.")
        clear_shape_preview()
        refresh_overlay()

    def on_shrink_click(_):
        apply_morphology("shrink")

    def on_expand_click(_):
        apply_morphology("expand")

    def on_reset_shape_click(_):
        clear_shape_preview()
        if tool_dropdown.value == "rectangle":
            update_info("Rectangle preview cleared.")
        else:
            update_info("Polygon preview cleared.")

    def close_polygon():
        if len(state["polygon_vertices"]) < 3:
            update_info("Add at least 3 polygon vertices before closing the polygon.")
            return
        state["polygon_closed"] = True
        state["drag_vertex_index"] = None
        btn_finish_polygon.description = "Commit polygon"
        refresh_polygon_preview()
        update_info("Polygon closed. Drag its vertices if needed, then commit it to the mask.")

    def on_finish_polygon_click(_):
        if not state["polygon_closed"]:
            close_polygon()
            return
        if len(state["polygon_vertices"]) < 3:
            update_info("Add at least 3 polygon vertices before committing.")
            return
        shape_mask = polygon_mask_from_vertices(state["edited_mask"].shape, state["polygon_vertices"])
        apply_shape_mask(shape_mask)
        update_info("Polygon committed. Start another polygon or apply the full mask edits.")

    def on_undo_click(_):
        if not state["history"]:
            update_info("Nothing to undo.")
            return
        state["edited_mask"][:] = state["history"].pop()
        clear_shape_preview()
        sync_undo_button()
        refresh_overlay()
        update_info("Last mask edit undone.")

    def on_apply_click(_):
        if tool_dropdown.value is None:
            update_info("Choose a drawing tool before applying a new mask.")
            return
        if tool_dropdown.value == "rectangle" and state.get("pending_rectangle_bounds") is not None:
            shape_mask = rectangle_mask_from_bounds(
                state["edited_mask"].shape,
                *state["pending_rectangle_bounds"],
            )
            apply_shape_mask(shape_mask)
        accepted = True
        if apply_callback is not None:
            callback_result = apply_callback(state["edited_mask"])
            if callback_result is False:
                accepted = False
        if accepted:
            cleanup_editor()
            if close_callback is not None:
                close_callback(applied=True)

    def on_cancel_click(_):
        cleanup_editor()
        if close_callback is not None:
            close_callback(applied=False)

    def on_alpha_change(change):
        if state["mask_artist"] is not None:
            state["mask_artist"].set_alpha(change["new"])
            state["fig"].canvas.draw_idle()

    def on_tool_change(change):
        if change["name"] != "value":
            return
        clear_shape_preview()
        selected_tool = change["new"]
        for button, tool in (
            (btn_tool_rectangle, "rectangle"),
            (btn_tool_polygon, "polygon"),
            (btn_tool_brush, "brush"),
        ):
            button.button_style = "primary" if selected_tool == tool else ""
        brush_controls.layout.display = "" if selected_tool == "brush" else "none"
        rectangle_controls.layout.display = "" if selected_tool == "rectangle" else "none"
        polygon_controls.layout.display = "" if selected_tool == "polygon" else "none"
        common_controls.layout.display = "" if selected_tool is not None else "none"
        mode_dropdown.layout.display = "" if selected_tool is not None else "none"
        btn_apply.disabled = selected_tool is None
        mode_dropdown.disabled = selected_tool is None
        if selected_tool is None:
            btn_apply.description = "Apply mask edits"
            btn_reset_shape.description = "Reset shape"
            tool_hint_html.value = ""
        elif selected_tool == "brush":
            btn_apply.description = "Apply mask edits"
            tool_hint_html.value = "<div style='font-size:12px;color:#56666d;'>Brush mode edits the mask directly. Use Undo if needed, then apply the full mask.</div>"
        elif selected_tool == "rectangle":
            btn_apply.description = "Apply rectangle"
            btn_reset_shape.description = "Clear rectangle"
            tool_hint_html.value = "<div style='font-size:12px;color:#56666d;'>Rectangle mode previews one shape at a time. Reposition it, then apply the rectangle.</div>"
        else:
            btn_apply.description = "Apply mask edits"
            btn_reset_shape.description = "Clear polygon"
            tool_hint_html.value = "<div style='font-size:12px;color:#56666d;'>Polygon mode places vertices on the image. Close the polygon, adjust if needed, then commit it.</div>"
        btn_finish_polygon.description = "Close polygon"
        if state["rectangle_selector"] is not None:
            state["rectangle_selector"].set_active(selected_tool == "rectangle")
            if hasattr(state["rectangle_selector"], "set_visible"):
                try:
                    state["rectangle_selector"].set_visible(selected_tool == "rectangle")
                except Exception:
                    pass
        sync_undo_button()
        update_info()
        if state["fig"] is not None:
            state["fig"].canvas.draw_idle()

    def select_tool(tool_name):
        if tool_dropdown.value != tool_name:
            tool_dropdown.value = tool_name
        else:
            on_tool_change({"name": "value", "new": tool_name})

    def on_rectangle_tool_click(_):
        select_tool("rectangle")

    def on_polygon_tool_click(_):
        select_tool("polygon")

    def on_brush_tool_click(_):
        select_tool("brush")

    tool_button_controls = widgets.HBox(
        [btn_tool_rectangle, btn_tool_polygon, btn_tool_brush],
        layout=widgets.Layout(
            display="flex",
            flex_flow="row wrap",
            gap="8px",
            width="100%",
        ),
    )
    tool_selector_panel = widgets.VBox(
        [tool_instruction_html, tool_button_controls],
        layout=widgets.Layout(
            gap="6px",
            width="100%",
            padding="0 0 4px 0",
        ),
    )
    tool_mode_controls = widgets.Box([mode_dropdown], layout=row_layout)
    common_controls = widgets.Box([overlay_alpha_slider], layout=row_layout)
    brush_controls = widgets.Box([brush_slider], layout=row_layout)
    rectangle_controls = widgets.Box([btn_reset_shape], layout=row_layout)
    polygon_controls = widgets.Box([btn_finish_polygon, btn_reset_shape], layout=row_layout)
    advanced_controls = widgets.Box(
        [morphology_pixels, btn_shrink, btn_expand],
        layout=row_layout,
    )
    advanced_panel = widgets.Accordion(children=[widgets.VBox([advanced_controls, btn_reset], layout=widgets.Layout(gap="8px"))])
    advanced_panel.set_title(0, "Advanced mask operations")
    advanced_panel.selected_index = None
    action_bar = widgets.Box(
        [btn_undo, btn_cancel, btn_apply],
        layout=widgets.Layout(
            display="flex",
            flex_flow="row wrap",
            gap="8px",
            width="100%",
            border_top="1px solid #d6e2df",
            padding="10px 0 0 0",
        ),
    )
    transient_widgets = [
        tool_selector_panel,
        tool_instruction_html,
        tool_button_controls,
        tool_mode_controls,
        common_controls,
        brush_controls,
        rectangle_controls,
        polygon_controls,
        advanced_controls,
        advanced_panel,
        action_bar,
        tool_dropdown,
        mode_dropdown,
        brush_slider,
        overlay_alpha_slider,
        morphology_pixels,
        btn_finish_polygon,
        btn_reset_shape,
        btn_undo,
        btn_shrink,
        btn_expand,
        btn_reset,
        btn_apply,
        btn_cancel,
        info_html,
        tool_hint_html,
        btn_tool_rectangle,
        btn_tool_polygon,
        btn_tool_brush,
    ]

    def cleanup_editor(*, clear_outputs=True):
        if state.get("cleanup_done"):
            return
        state["cleanup_done"] = True
        fig = state.get("fig")
        canvas = fig.canvas if fig is not None else None
        for cid_key in ("cid_press", "cid_release", "cid_move"):
            cid = state.get(cid_key)
            if canvas is not None and cid is not None:
                try:
                    canvas.mpl_disconnect(cid)
                except Exception:
                    pass
                state[cid_key] = None
        rectangle_selector = state.get("rectangle_selector")
        if rectangle_selector is not None:
            try:
                rectangle_selector.disconnect_events()
            except Exception:
                pass
            state["rectangle_selector"] = None
        for button, callback in (
            (btn_tool_rectangle, on_rectangle_tool_click),
            (btn_tool_polygon, on_polygon_tool_click),
            (btn_tool_brush, on_brush_tool_click),
            (btn_finish_polygon, on_finish_polygon_click),
            (btn_reset_shape, on_reset_shape_click),
            (btn_undo, on_undo_click),
            (btn_shrink, on_shrink_click),
            (btn_expand, on_expand_click),
            (btn_reset, on_reset_click),
            (btn_apply, on_apply_click),
            (btn_cancel, on_cancel_click),
        ):
            try:
                button.on_click(callback, remove=True)
            except Exception:
                pass
        try:
            overlay_alpha_slider.unobserve(on_alpha_change, names="value")
        except Exception:
            pass
        try:
            tool_dropdown.unobserve(on_tool_change, names="value")
        except Exception:
            pass
        if fig is not None:
            try:
                plt.close(fig)
            except Exception:
                pass
            state["fig"] = None
        close_widgets(transient_widgets)
        if clear_outputs:
            with output_widget:
                clear_output(wait=True)
            if controls_output_widget is not None:
                with controls_output_widget:
                    clear_output(wait=True)

    with controls_host:
        clear_output(wait=True)
        display(tool_selector_panel)
        display(tool_mode_controls)
        display(tool_hint_html)
        display(common_controls)
        display(brush_controls)
        display(rectangle_controls)
        display(polygon_controls)
        display(advanced_panel)
        display(action_bar)
        display(info_html)

    with output_widget:
        clear_output(wait=True)
        with plt.ioff():
            fig, ax = plt.subplots(figsize=get_ui_figure_size(display_image.shape))
        ax.imshow(display_image, interpolation="nearest", extent=image_extent)

        mask_artist = ax.imshow(
            to_display_mask(state["edited_mask"]),
            cmap=overlay_cmap,
            alpha=overlay_alpha_slider.value,
            interpolation="nearest",
            extent=image_extent,
        )
        preview_artist = ax.imshow(
            state["empty_preview"],
            cmap="Blues",
            alpha=0.18,
            interpolation="nearest",
            extent=image_extent,
        )
        polygon_line, = ax.plot([], [], color="cyan", linewidth=2, marker="o", markersize=4)

        ax.set_title(title)
        ax.axis("off")

        state["fig"] = fig
        state["ax"] = ax
        state["mask_artist"] = mask_artist
        state["preview_artist"] = preview_artist
        state["polygon_line"] = polygon_line
        useblit = bool(getattr(fig.canvas, "supports_blit", False))
        state["rectangle_selector"] = RectangleSelector(
            ax,
            on_rectangle_select,
            useblit=useblit,
            button=[1],
            minspanx=2,
            minspany=2,
            spancoords="pixels",
            interactive=True,
            drag_from_anywhere=True,
        )
        state["rectangle_selector"].set_active(False)
        if hasattr(state["rectangle_selector"], "set_visible"):
            try:
                state["rectangle_selector"].set_visible(False)
            except Exception:
                pass

        state["cid_press"] = fig.canvas.mpl_connect("button_press_event", on_press)
        state["cid_release"] = fig.canvas.mpl_connect("button_release_event", on_release)
        state["cid_move"] = fig.canvas.mpl_connect("motion_notify_event", on_move)

        btn_finish_polygon.on_click(on_finish_polygon_click)
        btn_reset_shape.on_click(on_reset_shape_click)
        btn_undo.on_click(on_undo_click)
        btn_shrink.on_click(on_shrink_click)
        btn_expand.on_click(on_expand_click)
        btn_reset.on_click(on_reset_click)
        btn_apply.on_click(on_apply_click)
        btn_cancel.on_click(on_cancel_click)
        btn_tool_rectangle.on_click(on_rectangle_tool_click)
        btn_tool_polygon.on_click(on_polygon_tool_click)
        btn_tool_brush.on_click(on_brush_tool_click)
        overlay_alpha_slider.observe(on_alpha_change, names="value")
        tool_dropdown.observe(on_tool_change, names="value")

        on_tool_change({"name": "value", "new": tool_dropdown.value})
        sync_undo_button()
        update_info()
        fig.tight_layout()
        fig.canvas.draw()
        display_editor_figure(fig)

    state["cleanup"] = cleanup_editor
    state["widgets"] = transient_widgets
    return state
