import os

import numpy as np


def read_header(hdrfile):
    """
    Read ENVI-style header and return:
        nrow, ncol, nwav, waves
    """
    recs = [rec.strip() for rec in open(hdrfile, "r")]

    samples = None
    lines = None
    bands = None
    w0ind = None

    for irec, rec in enumerate(recs):
        low = rec.lower()

        if low.startswith("samples"):
            samples = int(rec.split("=")[1])

        elif low.startswith("lines"):
            lines = int(rec.split("=")[1])

        elif low.startswith("default bands"):
            continue

        elif low.startswith("bands"):
            bands = int(rec.split("=")[1])

        elif "wavelength" in low:
            w0ind = irec + 1

    if samples is None or lines is None or bands is None:
        raise ValueError(f"Could not parse samples/lines/bands from header: {hdrfile}")

    if w0ind is None:
        raise ValueError(f"Could not find wavelength section in header: {hdrfile}")

    waves = np.array([
        float(rec.replace(",", "").replace("{", "").replace("}", "").strip())
        for rec in recs[w0ind:w0ind + bands]
    ])

    return {
        "nrow": samples,
        "ncol": lines,
        "nwav": bands,
        "waves": waves
    }


def read_raw(rawfile, shape, dtype=np.uint16):
    """
    Read raw binary hyperspectral file.

    Parameters
    ----------
    rawfile : str
    shape : tuple
        (bands, rows, cols)

    Returns
    -------
    ndarray
        shape = (bands, rows, cols)
    """
    return (
        np.fromfile(open(rawfile, "rb"), dtype)
        .reshape(shape[2], shape[0], shape[1])[:, :, ::-1]
        .transpose(1, 2, 0)
    )


def read_hyper(fpath, fname=None, full=True):
    """
    Read a hyperspectral cube from RAW + RAW.HDR

    Output cube shape:
        (bands, rows, cols)
    """
    if fname is not None:
        fpath = os.path.join(fpath, fname)

    hdr = read_header(fpath.replace("raw", "raw.hdr"))
    sh = (hdr["nwav"], hdr["nrow"], hdr["ncol"])

    if not full:
        return read_raw(fpath, sh)

    class Output:
        def __init__(self, fpath):
            self.filename = fpath
            self.data = read_raw(fpath, sh)
            self.waves = hdr["waves"]
            self.nwav = sh[0]
            self.nrow = sh[1]
            self.ncol = sh[2]

    return Output(fpath)


def preprocess_cube_for_display_and_masking(cube_data, waves,
                                            flip_y=True,
                                            crop_600_1700_if_512=True):
    """
    Apply the same convention used by the app:
    - optional crop to 600–1700 nm if original cube has 512 bands
    - optional vertical flip

    Input / output cube shape:
        (bands, rows, cols)
    """
    cube_data = cube_data.copy()
    waves = waves.copy()

    if crop_600_1700_if_512 and cube_data.shape[0] == 512:
        i1 = np.argmin(np.abs(waves - 600))
        i2 = np.argmin(np.abs(waves - 1700))
        cube_data = cube_data[i1:i2 + 1, :, :]
        waves = waves[i1:i2 + 1]

    if flip_y:
        cube_data = np.flip(cube_data, axis=1)

    return cube_data, waves


def load_new_raw_dataset(raw_file_path):
    """
    Read a raw scan and preprocess it for display/masking.

    Returns
    -------
    cube_data : ndarray
        shape = (bands, rows, cols)
    waves : ndarray
        shape = (bands,)
    """
    hsicube = read_hyper(raw_file_path)
    cube_data = hsicube.data
    waves = hsicube.waves

    cube_data, waves = preprocess_cube_for_display_and_masking(
        cube_data, waves,
        flip_y=True,
        crop_600_1700_if_512=True
    )

    return cube_data, waves


__all__ = [
    "load_new_raw_dataset",
    "preprocess_cube_for_display_and_masking",
    "read_header",
    "read_hyper",
    "read_raw",
]
