"""Application-level state transitions for dataset and project loading."""


def install_project_dataset(state, *, project_name, raw_path, cube_data, waves, false_rgb):
    """Install an existing project's raw dataset as the current editable session."""

    state["raw_file_path"] = raw_path
    state["cube_data"] = cube_data
    state["corrected_cube_data"] = None
    state["waves"] = waves
    state["false_rgb"] = false_rgb
    state["roi_mask"] = None
    state["current_project"] = project_name
    state["mask_selection_mode"] = "manual"


def install_new_raw_dataset(state, *, raw_path, cube_data, waves, false_rgb):
    """Install a newly loaded raw dataset as an unsaved editable session."""

    state["raw_file_path"] = raw_path
    state["current_project"] = None
    state["mask_selection_mode"] = "manual"
    state["cube_data"] = cube_data
    state["waves"] = waves
    state["false_rgb"] = false_rgb
    state["spectra_mode"] = "raw"


def open_masks_step(state):
    """Move the workflow to the Masks step after opening a saved project."""

    if hasattr(state, "set_workflow_position"):
        state.set_workflow_position(
            tab_index=1,
            primary_tab="Masks",
            inspector_open=True,
        )
        return
    state["workflow_tab_index"] = 1
    state["primary_tab"] = "Masks"
    state["inspector_open"] = True
