from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "architecture"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


TITLE = font(32, True)
SUBTITLE = font(17)
LABEL = font(18, True)
BODY = font(14)
SMALL = font(12)


PALETTE = {
    "ink": "#24323f",
    "muted": "#697586",
    "paper": "#f7f9fb",
    "line": "#8aa0b4",
    "entry": "#d9edf8",
    "state": "#fff1cf",
    "ui": "#e3f2df",
    "controller": "#f7e1eb",
    "app": "#ebe5ff",
    "domain": "#e0f0ff",
    "storage": "#ffe6d9",
    "artifact": "#edf0f2",
    "white": "#ffffff",
}


def wrap(draw: ImageDraw.ImageDraw, text: str, max_width: int, text_font: ImageFont.FreeTypeFont) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=text_font)[2] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def rounded_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    lines: list[str],
    fill: str,
    outline: str = "#c6d0da",
) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=14, fill=fill, outline=outline, width=2)
    draw.text((x1 + 18, y1 + 14), title, fill=PALETTE["ink"], font=LABEL)
    y = y1 + 44
    for line in lines:
        draw.text((x1 + 18, y), line, fill=PALETTE["ink"], font=BODY)
        y += 20


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = PALETTE["line"],
    width: int = 3,
) -> None:
    draw.line([start, end], fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = 11
    points = [
        end,
        (int(end[0] - size * math.cos(angle - math.pi / 7)), int(end[1] - size * math.sin(angle - math.pi / 7))),
        (int(end[0] - size * math.cos(angle + math.pi / 7)), int(end[1] - size * math.sin(angle + math.pi / 7))),
    ]
    draw.polygon(points, fill=color)


def double_arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]) -> None:
    arrow(draw, start, end)
    arrow(draw, end, start)


def center_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, text_font, fill=PALETTE["muted"]) -> None:
    bbox = draw.textbbox((0, 0), text, font=text_font)
    draw.text((xy[0] - (bbox[2] - bbox[0]) / 2, xy[1]), text, fill=fill, font=text_font)


def render_component_diagram() -> Path:
    img = Image.new("RGB", (1900, 1320), PALETTE["paper"])
    draw = ImageDraw.Draw(img)
    draw.text((64, 42), "Hyperspectral App Current Architecture", fill=PALETTE["ink"], font=TITLE)
    draw.text(
        (64, 84),
        "Notebook-launched, state-driven modular monolith with controllers around a central runtime state.",
        fill=PALETTE["muted"],
        font=SUBTITLE,
    )

    boxes = {
        "user": ((80, 160, 380, 250), "User / Notebook", ["HyperspectralApp.ipynb"], PALETTE["entry"]),
        "entry": ((520, 150, 900, 260), "Composition Root", ["app_ui.py", "build_app()", "wires widgets, controllers, callbacks"], PALETTE["entry"]),
        "state": ((1030, 150, 1420, 260), "Runtime State", ["app.state.AppState", "central source of truth", "dataset, masks, clusters, results"], PALETTE["state"]),
        "widgets": ((210, 365, 530, 485), "Widget Registry", ["ui.widgets.registry", "ipywidgets grouped by workflow area"], PALETTE["ui"]),
        "layout": ((610, 350, 980, 500), "Shell + Presentation", ["ui.layout", "ui.panels", "ui.components", "ui.presenters"], PALETTE["ui"]),
        "output": ((1070, 360, 1420, 490), "Notebook Output", ["ui.output_manager", "ui.widget_lifecycle", "workspace and figure display"], PALETTE["ui"]),
        "context": ((1490, 350, 1810, 500), "Read-only Context", ["ui.active_context", "core.state / core.models", "snapshots for UI summaries"], PALETTE["ui"]),
        "controllers": ((410, 610, 1490, 760), "Controllers", ["Data, Mask, Despiking, Clustering, SpectralCleanup, Analysis, Results,", "ProjectRecovery, WorkspaceDisplay, AppShell"], PALETTE["controller"]),
        "app": ((410, 860, 1490, 1010), "App Services / Workflow Helpers", ["selectors, workflow, refresh, save_rules, data_workflow, mask_workflow,", "cluster_workflow, cleanup_workflow, despike_state, results_workflow, recovery"], PALETTE["app"]),
        "io": ((80, 1090, 360, 1220), "Raw IO", ["hyperspectral_io.py", "raw/header loading"], PALETTE["domain"]),
        "domain": ((440, 1080, 980, 1230), "Scientific + Visualization Domain", ["preprocess, masks, clustering, analysis", "visualization creates Matplotlib figures"], PALETTE["domain"]),
        "storage": ((1060, 1080, 1420, 1230), "Persistence + Reporting", ["storage saves projects/artifacts", "reporting builds PDF bundles"], PALETTE["storage"]),
        "artifacts": ((1500, 1090, 1810, 1220), "Project Folders", ["masks, clusters, despike state", "analysis runs, figures, tables, PDFs"], PALETTE["artifact"]),
    }

    for key in boxes:
        rounded_box(draw, boxes[key][0], boxes[key][1], boxes[key][2], boxes[key][3])

    arrow(draw, (380, 205), (520, 205))
    arrow(draw, (900, 205), (1030, 205))
    arrow(draw, (705, 260), (705, 350))
    arrow(draw, (700, 260), (370, 365))
    arrow(draw, (900, 240), (1130, 360))

    arrow(draw, (535, 425), (610, 425))
    arrow(draw, (980, 425), (1070, 425))
    arrow(draw, (1420, 425), (1490, 425))
    arrow(draw, (1650, 500), (1325, 610))
    arrow(draw, (760, 500), (760, 610))
    arrow(draw, (1245, 490), (1245, 610))

    double_arrow(draw, (950, 610), (1120, 260))
    arrow(draw, (950, 760), (950, 860))
    double_arrow(draw, (1230, 860), (1230, 760))
    double_arrow(draw, (1160, 860), (1160, 260))

    arrow(draw, (510, 760), (240, 1090))
    arrow(draw, (760, 760), (710, 1080))
    arrow(draw, (1110, 760), (1240, 1080))
    arrow(draw, (880, 1010), (720, 1080))
    arrow(draw, (1120, 1010), (1200, 1080))
    arrow(draw, (360, 1155), (440, 1155))
    arrow(draw, (980, 1155), (1060, 1155))
    arrow(draw, (1420, 1155), (1500, 1155))
    arrow(draw, (1240, 1230), (1580, 1230))

    center_text(draw, (455, 182), "launches", SMALL)
    center_text(draw, (967, 182), "creates", SMALL)
    center_text(draw, (1018, 560), "callbacks update / UI reads", SMALL)
    center_text(draw, (950, 815), "orchestrates", SMALL)
    center_text(draw, (760, 1040), "domain processing", SMALL)
    center_text(draw, (1245, 1040), "save/load/export", SMALL)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "current_architecture.png"
    img.save(path)
    return path


def render_runtime_flow() -> Path:
    img = Image.new("RGB", (1800, 1040), PALETTE["paper"])
    draw = ImageDraw.Draw(img)
    draw.text((64, 42), "Runtime Flow", fill=PALETTE["ink"], font=TITLE)
    draw.text((64, 84), "How a user action moves through the notebook app.", fill=PALETTE["muted"], font=SUBTITLE)

    participants = [
        ("User", 120),
        ("Notebook", 330),
        ("app_ui", 540),
        ("AppState", 750),
        ("UI", 960),
        ("Controller", 1170),
        ("Domain", 1380),
        ("Storage", 1590),
    ]
    top = 160
    bottom = 910
    for name, x in participants:
        draw.rounded_rectangle((x - 78, top, x + 78, top + 46), radius=10, fill=PALETTE["white"], outline="#c6d0da", width=2)
        center_text(draw, (x, top + 13), name, BODY, fill=PALETTE["ink"])
        draw.line((x, top + 46, x, bottom), fill="#cbd5df", width=2)

    steps = [
        (120, 330, "launch notebook cell"),
        (330, 540, "build_app()"),
        (540, 750, "create state"),
        (540, 960, "create widgets + shell"),
        (540, 1170, "wire controllers/callbacks"),
        (1170, 960, "render workflow step"),
        (120, 960, "click/select/input"),
        (960, 1170, "callback event"),
        (1170, 750, "read/update APP_STATE"),
        (1170, 1380, "process / cluster / analyze / figure"),
        (1170, 1590, "save/load/report when needed"),
        (1380, 1170, "arrays, masks, results, figures"),
        (1590, 1170, "metadata, bundles, PDFs"),
        (1170, 960, "refresh panels/workspace/results"),
    ]

    y = 250
    for start_x, end_x, label in steps:
        arrow(draw, (start_x, y), (end_x, y))
        center_text(draw, ((start_x + end_x) // 2, y - 25), label, SMALL)
        y += 48

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "runtime_flow.png"
    img.save(path)
    return path


def main() -> None:
    component = render_component_diagram()
    flow = render_runtime_flow()
    print(component)
    print(flow)


if __name__ == "__main__":
    main()
