import multiprocessing
import os

import h5py
import numpy as np
import time
from datetime import datetime

# Parallel reads of virtual datasets (LCLS-II joined smalldata files over _partN.h5 files).
# Only small per-shot arrays qualify; detector arrays are read per batch elsewhere.
_PARALLEL_MAX_BYTES = 256 * 1024**2
_PARALLEL_TIMEOUT_S = 60


def _read_sources(task):
    """Read whole source datasets from one part file (runs in a worker process)."""
    path, items = task
    with h5py.File(path, "r") as fh:
        return [(key, lo, hi, fh[dset][()]) for key, dset, lo, hi in items]


def _plan_virtual_read(fh, key):
    """Source blocks [(file, dataset, first_row, last_row)] of a virtual dataset, or None if not a simple row split."""
    d = fh[key]
    if not d.is_virtual or d.size * d.dtype.itemsize > _PARALLEL_MAX_BYTES:
        return None
    blocks = []
    for m in d.virtual_sources():
        if (
            m.src_space.get_select_type() != h5py.h5s.SEL_ALL
            or m.vspace.get_select_type() != h5py.h5s.SEL_HYPERSLABS
            or m.vspace.get_select_hyper_nblocks() != 1
        ):
            return None
        lo, hi = m.vspace.get_select_bounds()
        if any(a != 0 or b != n - 1 for a, b, n in zip(lo[1:], hi[1:], d.shape[1:])):
            return None
        path = m.file_name
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(fh.filename)), path)
        blocks.append((path, m.dset_name, lo[0], hi[0]))
    rows = sorted((lo, hi) for _, _, lo, hi in blocks)
    if (
        len(rows) < 2
        or rows[0][0] != 0
        or rows[-1][1] != d.shape[0] - 1
        or any(b[0] != a[1] + 1 for a, b in zip(rows, rows[1:]))
    ):
        return None
    return blocks


def read_virtual_parallel(run_file, keys):
    """Read small virtual datasets by reading their part files in parallel; returns {} to mean "read serially"."""
    # A cold serial read of a joined smalldata file touches every part file one after another
    # (~1.5 s for four per-shot keys on S3DF Weka); reading the parts in parallel takes ~0.3 s.
    if (
        "fork" not in multiprocessing.get_all_start_methods()
        or multiprocessing.current_process().daemon
    ):
        return {}
    try:
        tasks, out = {}, {}
        with h5py.File(run_file, "r") as fh:
            for key in keys:
                if key not in fh:
                    continue
                blocks = _plan_virtual_read(fh, key)
                if blocks is None:
                    continue
                out[key] = np.empty(fh[key].shape, fh[key].dtype)
                for path, dset, lo, hi in blocks:
                    tasks.setdefault(path, []).append((key, dset, lo, hi))
        if len(tasks) < 2:
            return {}
        if hasattr(os, "sched_getaffinity"):
            cpus = len(os.sched_getaffinity(0))
        else:
            cpus = os.cpu_count() or 1
        with multiprocessing.get_context("fork").Pool(min(len(tasks), cpus, 16)) as pool:
            results = pool.map_async(_read_sources, list(tasks.items())).get(
                _PARALLEL_TIMEOUT_S
            )
        for res in results:
            for key, lo, hi, arr in res:
                if arr.shape != out[key][lo : hi + 1].shape or arr.dtype != out[key].dtype:
                    return {}
                out[key][lo : hi + 1] = arr
        return out
    except Exception:
        return {}


class spectroscopy_run:
    """
    A class to represent a run within a spectroscopy experiment. Not an LCLS run.
    """

    def __init__(
        self, spec_experiment, run, verbose=False, end_index=-1, start_index=0
    ):
        """
        Initializes a spectroscopy run instance.

        Parameters
        ----------
        spec_experiment : spectroscopy_experiment
            The parent spectroscopy experiment.
        run : int
            The run number.
        verbose : bool, optional
            Flag for verbose output. Defaults to False.
        end_index : int, optional
            Index to stop processing data. Defaults to -1.
        start_index : int, optional
            Index to start processing data. Defaults to 0.
        """
        self.spec_experiment = spec_experiment
        self.run_number = run
        self.run_file = "%s/%s_Run%04d.h5" % (
            self.spec_experiment.experiment_directory,
            self.spec_experiment.experiment_id,
            self.run_number,
        )
        self.status = [
            "New analysis of run %d located in: %s" % (self.run_number, self.run_file)
        ]
        self.status_datetime = [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
        self.verbose = verbose
        self.end_index = end_index
        self.start_index = start_index
        self.results = {}

    def update_status(self, update):
        """
        Updates the status log for the run.

        Parameters
        ----------
        update : str
            The status update message.
        """
        self.status.append(update)
        self.status_datetime.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if self.verbose:
            print(update)

    def get_run_shot_properties(self):
        """
        Retrieves shot properties from the run file.
        """
        # each mask is read once (it used to be read up to three times)
        keys = ["lightStatus/xray", "lightStatus/laser"]
        fast = read_virtual_parallel(self.run_file, keys)
        shots = slice(self.start_index, None if self.end_index == -1 else self.end_index)
        with h5py.File(self.run_file, "r") as fh:
            xray, laser = (
                np.array(fast[key][shots]) if key in fast else np.array(fh[key][shots])
                for key in keys
            )
        self.total_shots = xray.shape[0]
        xray_total = np.sum(xray)
        laser_total = np.sum(laser)
        self.xray = xray
        self.laser = laser
        self.simultaneous = np.logical_and(self.xray, self.laser)

        self.run_shots = {
            "Total": self.total_shots,
            "X-ray Total": xray_total,
            "Laser Total": laser_total,
        }
        self.update_status("Obtained shot properties")

    def get_scan_val(self):
        with h5py.File(self.run_file, "r") as fh:
            self.scan_var = fh["scan/scan_variable"]

    def set_arbitrary_filter(self, key="arbitrary_filter"):
        self.verbose = False
        with h5py.File(self.run_file, "r") as fh:
            self.arbitrary_filter = fh[key][self.start_index : self.end_index]

    def load_run_keys(self, keys, friendly_names):
        """
        Loads specified keys from the run file into memory.

        Parameters
        ----------
        keys : list
            List of keys to load from the hdf5 file
        friendly_names : list
            Corresponding list of friendly names for the keys.
        """
        start = time.time()
        fast = read_virtual_parallel(self.run_file, keys)
        shots = slice(self.start_index, None if self.end_index == -1 else self.end_index)
        with h5py.File(self.run_file, "r") as fh:
            for key, name in zip(keys, friendly_names):
                try:
                    if key in fast:
                        setattr(self, name, np.array(fast[key][shots]))
                    elif self.end_index == -1:
                        setattr(self, name, np.array(fh[key][self.start_index :]))
                    else:
                        setattr(
                            self,
                            name,
                            np.array(fh[key][self.start_index : self.end_index]),
                        )
                except KeyError as e:
                    self.update_status("Key does not exist: %s" % e.args[0])
                except MemoryError:
                    setattr(self, name, fh[key])
                    self.update_status(
                        "Out of memory error while loading key: %s. Not converted to np.array."
                        % key
                    )
        end = time.time()
        self.update_status(
            "HDF5 import of keys completed. Time: %.02f seconds" % (end - start)
        )

    def load_run_key_delayed(
        self,
        keys,
        friendly_names,
        transpose=False,
        rois=None,
        combine=True,
        row_range=None,
    ):
        """
        Loads specified keys from the run file without immediate conversion to numpy arrays.

        Parameters
        ----------
        keys : list
            List of keys to load.
        friendly_names : list
            Corresponding list of friendly names for the keys.
        transpose : bool, optional
            Flag to transpose the loaded data. Defaults to False.
        rois : list of lists, optional
            List of ROIs as pixel ranges along one dimension (default is None).
        combine : bool, optional
            Whether to combine ROIs into a single mask. Defaults to True.
        """
        start = time.time()
        fh = h5py.File(self.run_file, "r")

        for key, name in zip(keys, friendly_names):
            try:
                shot_slice = slice(
                    self.start_index, None if self.end_index == -1 else self.end_index
                )

                if row_range is not None:
                    r0, r1 = int(row_range[0]), int(row_range[1])
                    if transpose:
                        # row_range is in the transposed frame (axis 1 after transpose).
                        # In the raw HDF5 frame the transposed row axis is axis 2.
                        data = fh[key][shot_slice, :, r0:r1]  # h5py slicing already returns a new array
                    else:
                        data = fh[key][shot_slice, r0:r1, :]
                    # Record the crop origin so downstream steps can translate
                    # absolute (full-frame) ROI coordinates into cropped-array
                    # coordinates automatically. Stored per detector name.
                    if not hasattr(self, "_row_offset"):
                        self._row_offset = {}
                    self._row_offset[name] = r0
                else:
                    data = fh[key][shot_slice, :, :]

                if transpose:
                    data = np.transpose(data, axes=(0, 2, 1))
                    setattr(self, name, data)

                if rois is not None:
                    if combine:
                        mask = np.zeros(data.shape[2], dtype=bool)
                        for roi in rois:
                            start_col, end_col = roi
                            mask[start_col:end_col] = True
                        data = data[:, :, mask]
                        setattr(self, f"{name}_ROI_1", data)
                    else:
                        for idx, roi in enumerate(rois):
                            start_col, end_col = roi
                            roi_data = data[:, :, start_col:end_col]
                            setattr(self, f"{name}_ROI_{idx + 1}", roi_data)

                setattr(self, name, data)

            except KeyError as e:
                self.update_status(f"Key does not exist: {e.args[0]}")
            except MemoryError:
                if self.end_index == -1:
                    setattr(self, name, fh[key][self.start_index :, :, :])
                else:
                    setattr(
                        self, name, fh[key][self.start_index : self.end_index, :, :]
                    )
                self.update_status(
                    f"Out of memory error while loading key: {key}. Not converted to np.array."
                )

        end = time.time()
        self.update_status(
            f"HDF5 import of keys completed. Time: {end - start:.02f} seconds"
        )
        self.h5 = fh

    def load_sum_run_scattering(self, key, low=20, high=80):
        with h5py.File(self.run_file, "r") as fh:
            setattr(
                self,
                "scattering",
                np.nansum(np.nansum(fh[key][:, :, low:high], axis=1), axis=1),
            )

    def close_h5(self):
        self.h5.close()
        del self.h5

    def purge_all_keys(self, keys_to_keep):
        keys_to_keep = set(keys_to_keep)
        new_dict = {
            attr: value for attr, value in self.__dict__.items() if attr in keys_to_keep
        }
        self.__dict__ = new_dict
