"""Synthetic smalldata files for exercising the legacy controllers without S3DF."""

import h5py
import numpy as np

from XSpect.XSpect_Analysis import spectroscopy_experiment

EXPERIMENT_ID = "xtest"

# key/alias pairs as the beamtime notebooks set them, after the ccm -> energy rename
KEYS = ["epics/ccm_E", "epicsUser/ccm_E_setpoint", "tt/ttCorr", "epics/lxt",
        "enc/lasDelay", "ipm4/sum", "tt/AMPL"]
NAMES = ["energy", "energy_E_setpoint", "time_tool_correction", "lxt_ttc",
         "encoder", "ipm", "time_tool_ampl"]
XAS_KEYS = KEYS + ["epix_2/ROI_0_sum"]
XAS_NAMES = NAMES + ["epix"]

ENERGY_SETPOINTS = np.round(np.linspace(7.105, 7.135, 11), 4)
SCAN_SETPOINTS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
ROWS, COLS = 40, 30


def make_experiment(directory):
    """spectroscopy_experiment pointed at a local directory instead of the S3DF search."""
    exp = spectroscopy_experiment.__new__(spectroscopy_experiment)
    exp.lcls_run = 0
    exp.hutch = "xcs"
    exp.experiment_id = EXPERIMENT_ID
    exp.experiment_directory = str(directory)
    return exp


def run_path(directory, run):
    """
    Path of the synthetic smalldata file for `run` under `directory`.

    Same `<directory>/<EXPERIMENT_ID>_Run<NNNN>.h5` form (zero-padded four-digit run
    number) that the legacy `spectroscopy_run.run_file` uses, so files written by
    `write_run` are found by the controllers via `make_experiment(directory)`.
    `directory` may be a str or a pathlib.Path; the result is always a str.
    """
    return "%s/%s_Run%04d.h5" % (directory, EXPERIMENT_ID, run)


def write_run(directory, run, n=1200, seed=None):
    """
    One run with a von Hamos-like detector stack, timing, ipm, a mono energy step
    scan and a scan/var0 step scan. Laser-on shots at positive delay get an extra
    line at row 24 so difference spectra are nonzero.
    """
    rng = np.random.default_rng(run if seed is None else seed)
    xray = np.ones(n, dtype=np.int64)
    xray[::10] = 0
    laser = (np.arange(n) % 2).astype(np.int64)
    encoder = rng.uniform(-1.0, 9.0, n)
    lxt = np.full(n, 1e-13)
    tt = rng.normal(0.0, 0.05, n)
    ipm = rng.uniform(0.5e4, 1.5e4, n)
    ampl = np.full(n, 0.05)
    delays = lxt * 1e12 + encoder + tt

    rows = np.arange(ROWS)
    ground = np.exp(-0.5 * ((rows - 20) / 3.0) ** 2)
    excited = np.exp(-0.5 * ((rows - 24) / 2.0) ** 2)
    pumped = (laser == 1) & (delays > 0)
    profile = ground[None, :] + 0.2 * pumped[:, None] * excited[None, :]
    mean = 40.0 * (ipm / 1e4)[:, None, None] * profile[:, :, None] * np.ones(COLS)
    epix = rng.poisson(mean * xray[:, None, None]).astype(np.float32)

    step = np.repeat(np.arange(len(ENERGY_SETPOINTS)), int(np.ceil(n / len(ENERGY_SETPOINTS))))[:n]
    setpoint = ENERGY_SETPOINTS[step]
    energy = setpoint + rng.normal(0.0, 1e-5, n)
    edge = 1.0 / (1.0 + np.exp(-(energy - 7.12) / 0.002))
    xas = (ipm * (0.2 + edge) * xray).astype(np.float64)

    scan_step = np.repeat(np.arange(len(SCAN_SETPOINTS)), int(np.ceil(n / len(SCAN_SETPOINTS))))[:n]

    with h5py.File(run_path(directory, run), "w") as fh:
        fh["lightStatus/xray"] = xray
        fh["lightStatus/laser"] = laser
        fh["enc/lasDelay"] = encoder
        fh["epics/lxt"] = lxt
        fh["tt/ttCorr"] = tt
        fh["tt/AMPL"] = ampl
        fh["ipm4/sum"] = ipm
        fh["epics/ccm_E"] = energy
        fh["epicsUser/ccm_E_setpoint"] = setpoint
        fh["epix_2/ROI_0_sum"] = xas
        fh["epix_2/ROI_area"] = epix
        fh["scan/var0"] = SCAN_SETPOINTS[scan_step]
        fh["scan/motor_x"] = SCAN_SETPOINTS[scan_step]
