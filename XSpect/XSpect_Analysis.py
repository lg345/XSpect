import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector
import ipywidgets as widgets
from IPython.display import display
from scipy.ndimage import  rotate
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit,minimize
from scipy.signal import savgol_filter
import multiprocessing
import os
from functools import partial
import time
import sys
import argparse
from datetime import datetime
import tempfile
import pickle
import glob
import copy
import warnings

# Bump this whenever a change to the primary analysis alters the per-batch numbers.
# The config comparison in compare_cache_config catches changed settings, but it
# cannot see a change in the analysis maths itself, so an older cache would still
# load and silently mix old numbers with new ones.
# Version 2: shot batches now cover their full inclusive range (the last shot of
# every batch used to be dropped), so version 1 caches hold slightly different sums.
# Version 3: the cache config records the user's shot filters and `scattering`,
# which older caches lack, so they are reprocessed rather than reused blindly.
_CACHE_VERSION = 3


class _CachedBatch:
    """
    Attribute holder for a shot batch rehydrated from a cache file.

    `pool_batch_statistics` reaches into a batch only through
    `getattr(batch, key, None)`, so a merged cache entry needs attribute access and
    nothing else. Keeping this separate from `spectroscopy_run` is what lets the
    cache store plain dicts instead of pickled class instances, so a cache written
    today still loads after `spectroscopy_run` is refactored.

    Parameters
    ----------
    attributes : dict
        Attribute name to value, as written by `SpectroscopyAnalysis._batch_to_dict`.
    """

    def __init__(self, attributes):
        """
        Store every entry of `attributes` as an instance attribute.

        Nothing else is set: the object has exactly the keys of the dict, which
        are the per-batch arrays and scalars `SpectroscopyAnalysis._batch_to_dict`
        kept (for example `run_number`, `start_index`, `end_index`, `time_bins`
        and the `<roi>_..._time_binned`, `_std` and `_bincount` results).

        Parameters
        ----------
        attributes : dict
            Attribute name to value, as stored in a run cache payload.
        """
        self.__dict__.update(attributes)

    def __repr__(self):
        """
        Return a short description naming the run and shot range of the batch.

        `run_number`, `start_index` and `end_index` are looked up with
        `getattr(..., None)`, so a batch missing any of them still prints
        without raising.

        Returns
        -------
        str
            For example `_CachedBatch(run_number=12, start_index=0, end_index=5000)`.
        """
        return '_CachedBatch(run_number=%r, start_index=%r, end_index=%r)' % (
            getattr(self, 'run_number', None),
            getattr(self, 'start_index', None),
            getattr(self, 'end_index', None))


class experiment:
    """
    An LCLS experiment and the location of its smalldata HDF5 files.

    Constructing one calls `get_experiment_directory`, which probes the S3DF
    and older LCLS paths in turn and raises if none of them exists and is
    non-empty, so an instance always carries a usable `experiment_directory`.
    `spectroscopy_run` builds its run file name,
    `<experiment_directory>/<experiment_id>_RunNNNN.h5`, from these
    attributes. Base class of `spectroscopy_experiment`.

    Attributes
    ----------
    lcls_run : str or int
        LCLS run period identifier, stored as given (for example 21). Not the
        DAQ run number.
    hutch : str
        Hutch name, for example 'xcs'.
    experiment_id : str
        Experiment identifier, for example 'xcsl1004021'.
    experiment_directory : str
        First existing, non-empty smalldata directory found for the experiment.
    """
    def __init__(self, lcls_run, hutch, experiment_id):
        """
        Initializes an experiment instance.

        Parameters
        ----------
        lcls_run : str
            LCLS run identifier. The LCLS run not the scan/run. Example: 21
        hutch : str
            Hutch name. Example: xcs
        experiment_id : str
            Experiment identifier. Example: xcsl1004021
        """
        self.lcls_run = lcls_run
        self.hutch = hutch
        self.experiment_id = experiment_id
        self.get_experiment_directory()
    def get_experiment_directory(self):
        """
        Determines and returns the directory of the experiment based on the hutch and experiment ID. 
        It attempts the various paths LCLS has had over the years with recent S3DF paths being the first attempt.

        Returns
        -------
        str
            The directory of the experiment.

        Raises
        ------
        Exception
            If the directory cannot be found.
        """
        experiment_directories = [
        '/sdf/data/lcls/ds/%s/%s/hdf5/smalldata',
        '/reg/data/drpsrcf/%s/%s/scratch/hdf5/smalldata',
        '/cds/data/drpsrcf/%s/%s/scratch/hdf5/smalldata',
        '/reg/d/psdm/%s/%s/hdf5/smalldata'
        ]
        for directory in experiment_directories:
            experiment_directory = directory % (self.hutch, self.experiment_id)
            if os.path.exists(experiment_directory) and os.listdir(experiment_directory):
                self.experiment_directory=experiment_directory
                return experiment_directory
        raise Exception("Unable to find experiment directory.")

class spectroscopy_experiment(experiment):
    """
    A class to represent a spectroscopy experiment. 
    Trying to integrate methods that incorporate meta parameters of the experiment but did not follow through.
    """
    def __init__(self, *args, **kwargs):
        """
        Forward all arguments to `experiment.__init__`.

        Sets the same attributes as the base class: `lcls_run`, `hutch`,
        `experiment_id` and `experiment_directory`. Nothing spectroscopy-specific
        is added until `add_detector` is called.
        """
        super().__init__(*args, **kwargs)
    def add_detector(self, detector_name, detector_dimensions):
        """
        Record a detector name and its dimensions on the experiment.

        Sets `detector_name` and `detector_dimensions` verbatim. Nothing else in
        this module or in the controllers reads them; the detector keys actually
        used are passed to `spectroscopy_run.load_run_keys` and
        `load_run_key_delayed` directly.

        Parameters
        ----------
        detector_name : str
            Name of the detector.
        detector_dimensions : tuple or list
            Detector dimensions, stored as given.
        """
        self.detector_name = detector_name
        self.detector_dimensions = detector_dimensions

class spectroscopy_run:
    """
    A class to represent a run within a spectroscopy experiment. Not an LCLS run. 
    """
    def __init__(self,spec_experiment,run,verbose=False,end_index=-1,start_index=0):
        """
        Initializes a spectroscopy run instance.

        Parameters
        ----------
        spec_experiment : spectroscopy_experiment
            The parent spectroscopy experiment.
        run : int
            The run number.
        verbose : bool, optional
            Flag for verbose output used for printing all of the status updates. 
            These statuses are also available in the object itself. Defaults to False.
        end_index : int, optional
            Index to stop processing data. Defaults to -1.
        start_index : int, optional
            Index to start processing data. Defaults to 0.
            These indices are used for batch analysis. 
        """
        self.spec_experiment=spec_experiment
        self.run_number=run
        self.run_file='%s/%s_Run%04d.h5' % (self.spec_experiment.experiment_directory, self.spec_experiment.experiment_id, self.run_number)
        self.status=['New analysis of run %d located in: %s' % (self.run_number,self.run_file)]
        self.status_datetime=[datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
        self.verbose=verbose
        self.end_index=end_index
        self.start_index=start_index

    def get_scan_val(self):
        """
        Retrieves the scan variable from the HDF5 file of the run. 
        This is specifically for runengine scans that tag the variable in the hdf5 file. E.g. useful for processing alignment scans
        """
        with h5py.File(self.run_file, 'r') as fh:
            self.scan_var=fh['scan/scan_variable']
            
        
    def update_status(self,update):
        """
        Updates the status log for the run and appends it to the objects status/datetime attibutes.
        If verbose then it prints it.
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
        Retrieves shot properties from the run file, including total shots and simultaneous laser and X-ray shots.
        """
        with h5py.File(self.run_file, 'r') as fh:
            if self.end_index == -1:
                self.total_shots = fh['lightStatus/xray'][self.start_index:].shape[0]
                xray_total = np.sum(fh['lightStatus/xray'][self.start_index:])
                laser_total = np.sum(fh['lightStatus/laser'][self.start_index:])
                self.xray = np.array(fh['lightStatus/xray'][self.start_index:])
                self.laser = np.array(fh['lightStatus/laser'][self.start_index:])
                self.simultaneous=np.logical_and(self.xray,self.laser)
            else:
                self.total_shots = fh['lightStatus/xray'][self.start_index:self.end_index].shape[0]
                xray_total = np.sum(fh['lightStatus/xray'][self.start_index:self.end_index])
                laser_total = np.sum(fh['lightStatus/laser'][self.start_index:self.end_index])
                self.xray = np.array(fh['lightStatus/xray'][self.start_index:self.end_index])
                self.laser = np.array(fh['lightStatus/laser'][self.start_index:self.end_index])
                self.simultaneous=np.logical_and(self.xray,self.laser)
            
        self.run_shots={'Total':self.total_shots,'X-ray Total':xray_total,'Laser Total':laser_total}
        self.update_status('Obtained shot properties')
    def set_arbitrary_filter(self,key='arbitrary_filter'):
        """
        Load a per-shot 0/1 mask from the run file as `arbitrary_filter`.

        Reads `fh[key][start_index:end_index]` from the run's HDF5 file. Unlike
        `load_run_keys`, the `end_index=-1` default is not special-cased, so in
        that case the last shot of the file is left out. The dataset is normally
        the one written by `XESBatchAnalysisRotation.append_arbitrary_filtering`
        (a float array with 1 at the shot indices listed in a zero-padded
        `NNN_indices.txt` file for run NNN, 0 elsewhere), and that class's
        `primary_analysis_static` ANDs it with the X-ray mask through
        `union_shots(f, 'epix', ['xray', 'arbitrary_filter'], new_key=False)`,
        which keeps only the surviving shots in `epix` itself.

        As a side effect this sets `verbose` to False, silencing later status
        printing for this run.

        Parameters
        ----------
        key : str, optional
            HDF5 dataset holding the mask (default 'arbitrary_filter').
        """
        self.verbose=False
        with h5py.File(self.run_file, 'r') as fh:
            self.arbitrary_filter = fh[key][self.start_index:self.end_index]
    
    def load_run_keys(self, keys, friendly_names):
        """
        Loads specified keys from the run file into memory.

        Parameters
        ----------
        keys : list
            List of keys to load from the hdf5 file
        friendly_names : list
            Corresponding list of friendly names for the keys. Some keys are special to the subsequent analyis e.g. epix and ipm. 
        """
        start=time.time()
        with h5py.File(self.run_file, 'r') as fh:
            for key, name in zip(keys, friendly_names):
                
                try:
                    if self.end_index == -1:
                        setattr(self, name, np.array(fh[key][self.start_index:]))
                    else:
                        setattr(self, name, np.array(fh[key][self.start_index:self.end_index]))
                except KeyError as e:
                    self.update_status(f'{key} Key does not exist: {e.args[0]}')
                except MemoryError:
                    setattr(self, name, fh[key])
                    self.update_status('Out of memory error while loading key: %s. Not converted to np.array.' % key)
        end=time.time()
        self.update_status('HDF5 import of keys completed. Time: %.02f seconds' % (end-start))
    def load_run_key_delayed(self, keys, friendly_names, transpose=False, rois=None, combine=True):
        """
        Loads specified keys from the run file into memory without immediate conversion to numpy arrays. 
        Supports applying multiple ROIs in one dimension that can be combined into a single mask or handled separately.

        Parameters
        ----------
        keys : list
            List of keys to load.
        friendly_names : list
            Corresponding list of friendly names for the keys.
        transpose : bool, optional
            Flag to transpose the loaded data. Defaults to False.
        rois : list of lists, optional
            List of ROIs (regions of interest) as pixel ranges along one dimension (default is None).
            Each ROI should be in the form [start_col, end_col].
        combine : bool, optional
            Whether to combine ROIs into a single mask. Defaults to True.
        """
        start = time.time()
        fh = h5py.File(self.run_file, 'r')

        for key, name in zip(keys, friendly_names):
            try:
                # Load the data from the file for the given key
                if self.end_index == -1:
                    data = fh[key][self.start_index:, :, :]
                else:
                    data = fh[key][self.start_index:self.end_index, :, :]

                #print(data.shape)

                if transpose:
                    data = np.transpose(data, axes = (0, 2, 1))
                    setattr(self, name, data)

                # Apply one-dimensional ROIs if specified
                if rois is not None:
                    if combine:
                        # Combine multiple ROIs into a single mask
                        mask = np.zeros(data.shape[2], dtype=bool)  # Mask along the third dimension (spatial)
                        for roi in rois:
                            start_col, end_col = roi
                            mask[start_col:end_col] = True
                        # Apply the mask to select the ROI from the third dimension
                        data = data[:, :, mask]
                        setattr(self, f"{name}_ROI_1", data)
                    else:
                        # Handle each ROI separately, storing the results as different attributes
                        for idx, roi in enumerate(rois):
                            start_col, end_col = roi
                            roi_data = data[:, :, start_col:end_col]
                            setattr(self, f"{name}_ROI_{idx+1}", roi_data)

                setattr(self, name, data)

                # if transpose:
                #     setattr(self, name, np.transpose(data, axes=(1, 2)))

            except KeyError as e:
                self.update_status(f'{key} Key does not exist: {e.args[0]}')
            except MemoryError:
                if self.end_index == -1:
                    setattr(self, name, fh[key][self.start_index:, :, :])
                else:
                    setattr(self, name, fh[key][self.start_index:self.end_index, :, :])
                self.update_status(f'Out of memory error while loading key: {key}. Not converted to np.array.')

        end = time.time()
        self.update_status(f'HDF5 import of keys completed. Time: {end - start:.02f} seconds')
        self.h5 = fh



    def load_sum_run_scattering(self,key,low=20,high=80):
        """
        Sums the scattering data across the specified range.

        Parameters
        ----------
        key : str
            The key to sum the scattering data from.
        low : int
            Low index for summing
        high: int 
            high index for summing
            These indices should be chosen over the water ring or some scattering of interest.

        Only the shots in [start_index, end_index) are read, as in load_run_keys, so
        the result lines up with the other per-shot keys of a batch.
        """
        end = None if self.end_index == -1 else self.end_index
        with h5py.File(self.run_file, 'r') as fh:
            setattr(self, 'scattering', np.nansum(np.nansum(fh[key][self.start_index:end,:,low:high],axis=1),axis=1))
        
    def close_h5(self):
        """
        Closes the HDF5 file handle.
        Again, avoiding memory issues.
        """
        self.h5.close()
        del self.h5
    
    def purge_all_keys(self,keys_to_keep):
        """
        Purges all keys from the object except those specified. Again avoid OOM in the analyis object.

        Parameters
        ----------
        keys_to_keep : list
            List of keys to retain.
        """
                
        keys_to_keep = set(keys_to_keep)  # Remove duplicates by converting to a set
        new_dict = {attr: value for attr, value in self.__dict__.items() if attr in keys_to_keep}
        self.__dict__ = new_dict
        
class SpectroscopyAnalysis:
    """
    A class to perform analysis on spectroscopy data.
    """
    def __init__(self):
        """
        Create an analysis helper; no attributes are set.

        Every method takes the `spectroscopy_run` (or controller) it works on as
        an argument, so instances carry no state of their own; the only
        class-level data are the `_CACHE_*` constants used by the run cache. The
        exception is `pixels_to_patch`, which `patch_pixels` and
        `patch_pixels_1d` read from the instance and which the controllers
        assign onto it before calling `patch_pixels`.
        """
        pass

    # ------------------------------------------------------------------
    # Per-run result cache
    #
    # Primary analysis is the expensive part - ADU filtering, rotation, shot
    # sorting and time binning over every shot. These helpers write one file per
    # run holding the time-binned per-batch arrays, so adding a run to an analysis
    # only processes the new run and merges the rest back from disk.
    # ------------------------------------------------------------------

    # Config that changes the numbers a run produces, and so must match before a
    # cache can be reused. keys_to_save, which is extended during analysis, and
    # purely operational settings (verbose, runs, cores) are left out on purpose.
    # The user's shot filters are recorded separately as 'user_filters' in
    # cache_config, without the delay-range filters the analyses append themselves.
    # `increment` belongs here even though it looks like a performance knob: it sets
    # the batch boundaries, which set the per-batch bincounts, which weight the
    # pooled variance in pool_batch_statistics. The summed spectra are unchanged by
    # it but the error bars are not.
    _CACHE_CONFIG_KEYS = ['rois', 'combine_rois', 'adu_cutoff', 'angle', 'time_bins',
                          'use_droplets', 'keys', 'friendly_names', 'key_epix',
                          'friendly_name_epix', 'lxt_key', 'import_roi', 'transpose',
                          'patch_mode', 'arbitrary_filter', 'hitfind', 'xes_line',
                          'crystal_dict', 'pixels_to_patch', 'increment',
                          'crystal_d_space', 'crystal_radius',
                          'crystal_detector_distance', 'scattering',
                          # the time axis may be given through these instead of time_bins, and
                          # a truncated run must not be reused for a full-run request
                          'mintime', 'maxtime', 'numpoints', 'time_step', 'start_index', 'end_index']

    _CACHE_SCALAR_TYPES = (bool, int, float, str, datetime, np.bool_, np.integer,
                           np.floating, np.complexfloating)

    # Per-batch attributes left out of the cache by default because they are exactly
    # derivable and nothing reads them back. `_reduced_err` is std*sqrt(bincount)
    # (reduce_detector_temporal), and pool_batch_statistics recomputes the pooled
    # error from _std and _bincount rather than reading any batch's _err - so the
    # aggregate <roi>_summed_laser_on_err that users actually plot is unaffected.
    # On a real XES run these are a quarter of the cache. Pass omit_suffixes=() to
    # save_run_cache, or set cache_omit_derivable=False on the controller, to keep
    # them.
    _CACHE_OMIT_SUFFIXES = ('_reduced_err',)

    def _cache_status(self, analysis_object, message):
        """Route a cache message through the object's status log, or print it."""
        if hasattr(analysis_object, 'update_status'):
            analysis_object.update_status(message)
        else:
            print(message)

    def cache_config(self, analysis_object):
        """
        Collect the result-affecting configuration of an analysis object.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            The controller whose configuration should be recorded.

        Returns
        -------
        dict
            The subset of `_CACHE_CONFIG_KEYS` present on the object. Entries that
            are unset, such as the `hasattr`-guarded `crystal_dict` and
            `pixels_to_patch`, are simply absent.
        """
        config = {}
        # A controller can name further keys that decide its numbers but would be
        # wrong to record for everyone: `filters` is mutated during the temporal
        # analysis, so only ScanAnalysis_1D_XES, which leaves it alone, adds it.
        extra_keys = list(getattr(analysis_object, 'cache_config_extra_keys', ()))
        for key in self._CACHE_CONFIG_KEYS + extra_keys:
            if hasattr(analysis_object, key):
                config[key] = getattr(analysis_object, key)
        # The user's shot filters decide which shots are binned. The temporal analyses
        # append their own delay-range filters (marked 'Generated') on every call, so
        # only the filters added with add_filter are recorded.
        config['user_filters'] = [{k: v for k, v in f.items() if k != 'Generated'}
                                  for f in getattr(analysis_object, 'filters', [])
                                  if not f.get('Generated')]
        # Which code produced the numbers is part of the configuration: switching
        # between XESBatchAnalysis and XESBatchAnalysisRotation, or redirecting
        # primary_analysis through method=, changes the result for an otherwise
        # identical setup.
        config['analysis_class'] = type(analysis_object).__name__
        config['analysis_method'] = getattr(analysis_object, 'cache_method', None) \
            or 'primary_analysis'
        return config

    def _config_values_equal(self, first, second):
        """Compare two config values, descending into arrays, dicts and sequences."""
        if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
            first_array, second_array = np.asarray(first), np.asarray(second)
            if first_array.shape != second_array.shape:
                return False
            numeric = 'iufb'
            if first_array.dtype.kind != second_array.dtype.kind and not (
                    first_array.dtype.kind in numeric and second_array.dtype.kind in numeric):
                return False
            if first_array.dtype.kind in 'fc' or second_array.dtype.kind in 'fc':
                # NaN is a legitimate value in a user-supplied axis, so treat it as
                # equal to itself. Done by hand rather than with array_equal's
                # equal_nan, which needs numpy >= 1.19 and raises on integer dtypes -
                # these files are read under whatever psana environment is loaded.
                both_nan = np.isnan(first_array) & np.isnan(second_array)
                return bool(np.all(both_nan | (first_array == second_array)))
            return bool(np.array_equal(first_array, second_array))
        if isinstance(first, dict) and isinstance(second, dict):
            if set(first) != set(second):
                return False
            return all(self._config_values_equal(first[key], second[key]) for key in first)
        if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
            if len(first) != len(second):
                return False
            return all(self._config_values_equal(a, b) for a, b in zip(first, second))
        try:
            return bool(first == second)
        except Exception:
            return False

    def _describe_config_value(self, value):
        """Render a config value compactly enough to read in an error message."""
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return 'empty array'
            if value.ndim == 1 and value.size > 4 and value.dtype.kind in 'fiu':
                steps = np.diff(value)
                if steps.size and np.allclose(steps, steps[0]):
                    step_text = '%g' % steps[0]
                else:
                    step_text = 'uneven'
                return '%d values %g to %g step %s' % (value.size, value[0], value[-1],
                                                       step_text)
            return repr(value.tolist())
        return repr(value)

    def compare_cache_config(self, cached, current):
        """
        Describe every difference between a cached and a current configuration.

        Parameters
        ----------
        cached : dict
            Configuration recorded in the cache file.
        current : dict
            Configuration of the analysis object now, from `cache_config`.

        Returns
        -------
        list of str
            One readable line per differing key. Empty when the two agree, which is
            the only case in which a cache may be reused.
        """
        # A controller that has not run yet carries increment=None. Adopt the cached
        # batch size instead of flagging it, so caches can be listed and merged in a
        # fresh kernel; merge_run_caches pins it from the first cache it loads.
        adoptable = {key for key in ('increment',) if current.get(key) is None and key in cached}
        differences = []
        for key in sorted(set(cached) | set(current)):
            if key in adoptable:
                continue
            if key not in cached:
                differences.append('%s: absent from cache, now %s'
                                   % (key, self._describe_config_value(current[key])))
            elif key not in current:
                differences.append('%s: cached %s, now unset'
                                   % (key, self._describe_config_value(cached[key])))
            elif not self._config_values_equal(cached[key], current[key]):
                differences.append('%s: cached %s, now %s'
                                   % (key, self._describe_config_value(cached[key]),
                                      self._describe_config_value(current[key])))
        return differences

    def _cache_experiment_info(self, analysis_object, experiment=None):
        """
        Record which experiment a cache belongs to.

        `purge_all_keys` drops `spec_experiment` from every batch, so a cached batch
        has no way to identify its own experiment. Store it alongside instead.
        """
        info = {}
        source = experiment
        if source is None:
            source = getattr(analysis_object, 'cache_experiment', None)
        if source is not None:
            for key in ('hutch', 'experiment_id', 'lcls_run', 'experiment_directory'):
                if hasattr(source, key):
                    info[key] = getattr(source, key)
        return info

    def cache_path(self, analysis_object, run, cache_dir='XSpect_processed', experiment=None):
        """
        Build the cache filename for one run.

        Deterministic by design: the dead `saveobject` stamps the time into its
        filename, which makes the result impossible to look up again.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Used only to fall back on a stored experiment when `experiment` is None.
        run : int
            Run number.
        cache_dir : str, optional
            Directory holding the cache files (default 'XSpect_processed').
        experiment : spectroscopy_experiment, optional
            Supplies the experiment id for the filename.

        Returns
        -------
        str
            Path of the form `<cache_dir>/<experiment_id>_Run<NNNN>.pkl`, matching
            the `%s_Run%04d.h5` smalldata naming convention.
        """
        info = self._cache_experiment_info(analysis_object, experiment)
        experiment_id = info.get('experiment_id', 'experiment')
        # a non-default per-batch method (primary_analysis_static, ...) gets its own file,
        # so a static and a time-resolved analysis of one run no longer overwrite each other
        method = getattr(analysis_object, 'cache_method', None) or 'primary_analysis'
        suffix = '' if method == 'primary_analysis' else '_' + method
        return os.path.join(cache_dir, '%s_Run%04d%s.pkl' % (experiment_id, int(run), suffix))

    def _cacheable(self, value):
        """Whether a value is a plain array/scalar/container safe to pickle."""
        if value is None or isinstance(value, self._CACHE_SCALAR_TYPES):
            return True
        if isinstance(value, np.ndarray):
            # Object arrays can hold anything, including an h5py Dataset.
            return value.dtype.kind != 'O'
        if isinstance(value, (list, tuple)):
            return all(self._cacheable(item) for item in value)
        if isinstance(value, dict):
            return all(isinstance(key, str) and self._cacheable(item)
                       for key, item in value.items())
        return False

    def _batch_to_dict(self, batch, omit_suffixes=()):
        """
        Reduce one shot batch to a plain dict of arrays and scalars.

        Parameters
        ----------
        batch : spectroscopy_run
            The analyzed shot batch to reduce.
        omit_suffixes : tuple of str, optional
            Attribute-name suffixes to leave out deliberately. See
            `_CACHE_OMIT_SUFFIXES`.

        Returns
        -------
        tuple of (dict, list of str, list of str)
            The cacheable attributes, a description of anything that could not be
            serialized, and the names deliberately omitted. A batch cached before
            `purge_all_keys` can still be holding an open `h5py.File` at `h5` or a
            raw `h5py.Dataset`; those are dropped and reported rather than raising,
            so a stray reference cannot abort a long analysis at the very last step.
        """
        kept = {}
        skipped = []
        omitted = []
        for name, value in vars(batch).items():
            if any(name.endswith(suffix) for suffix in omit_suffixes):
                omitted.append(name)
                continue
            if name.startswith('_'):
                continue
            if self._cacheable(value):
                kept[name] = value
            else:
                skipped.append('%s (%s)' % (name, type(value).__name__))
        return kept, skipped, omitted

    def save_run_cache(self, analysis_object, run, batches, cache_dir='XSpect_processed',
                       experiment=None, complete=True, n_expected=None,
                       omit_suffixes=None):
        """
        Write one run's primary-analysis output to a cache file.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Supplies the configuration recorded with the data.
        run : int
            Run number.
        batches : list
            The analyzed shot batches belonging to this run.
        cache_dir : str, optional
            Destination directory, created if absent (default 'XSpect_processed').
        experiment : spectroscopy_experiment, optional
            Recorded as provenance and used for the filename.
        complete : bool, optional
            False marks a run whose batches did not all come back. Such a cache is
            refused by `merge_run_caches` unless explicitly allowed.
        n_expected : int, optional
            Batches that should have been produced, for the completeness record.
        omit_suffixes : tuple of str, optional
            Attribute-name suffixes to leave out. Defaults to
            `_CACHE_OMIT_SUFFIXES`, which drops the derivable per-batch `_err`
            arrays. Pass an empty tuple to cache everything.

        Returns
        -------
        str
            Path written.
        """
        if omit_suffixes is None:
            omit_suffixes = self._CACHE_OMIT_SUFFIXES

        os.makedirs(cache_dir, exist_ok=True)
        path = self.cache_path(analysis_object, run, cache_dir=cache_dir,
                               experiment=experiment)

        batch_dicts = []
        skipped = set()
        omitted = set()
        for batch in batches:
            kept, dropped, left_out = self._batch_to_dict(
                batch, omit_suffixes=omit_suffixes)
            batch_dicts.append(kept)
            skipped.update(dropped)
            omitted.update(left_out)

        if skipped:
            self._cache_status(analysis_object,
                               'Run %s cache skipped non-serializable attributes: %s'
                               % (run, ', '.join(sorted(skipped))))
            # Dropping h5 or spec_experiment is expected and harmless. Dropping a
            # binned data array is not: combine_runs decides an ROI is absent when
            # its _time_binned key is missing and skips it silently, so the loss
            # would show up as a quietly vanished ROI rather than an error.
            lost_data = sorted(name for name in skipped
                               if '_time_binned' in name or '_bincount' in name
                               or name.endswith('_std') or name.endswith('_err')
                               or name.endswith('_energy'))
            if lost_data:
                raise TypeError(
                    'Run %s has binned result attributes that cannot be cached: %s. '
                    'Caching would silently drop them and combine_runs would then '
                    'skip the affected ROI without error.' % (run, ', '.join(lost_data)))

        payload = {'version': _CACHE_VERSION,
                   'run': int(run),
                   'created': datetime.now().isoformat(timespec='seconds'),
                   'experiment': self._cache_experiment_info(analysis_object, experiment),
                   'config': self.cache_config(analysis_object),
                   # Self-describing: a reader can tell an omitted key from one that
                   # was never produced.
                   'omitted': sorted(omitted),
                   'complete': bool(complete),
                   'n_batches': len(batch_dicts),
                   'n_batches_expected': (len(batch_dicts) if n_expected is None
                                          else int(n_expected)),
                   'sample': self._sample_for_new_cache(analysis_object, run, path),
                   'batches': batch_dicts}

        self._write_cache_payload(path, payload)

        message = 'Cached run %s (%d batches) to %s' % (run, len(batch_dicts), path)
        if payload['sample'] is not None:
            message += ', sample %r' % payload['sample']
        if omitted:
            message += ' (omitted derivable %s)' % ', '.join(
                sorted({name.split('_reduced_')[-1] for name in omitted}))
        self._cache_status(analysis_object, message)
        return path

    def _write_cache_payload(self, path, payload):
        """
        Write a cache payload beside the target and rename it into place, so an
        interrupted write cannot leave a truncated file that loads as a silently
        short run.
        """
        # A private temporary file per writer, so two analyses caching the same run
        # at the same time cannot truncate or rename each other's half-written payload.
        fd, temporary_path = tempfile.mkstemp(prefix=os.path.basename(path) + '.', suffix='.tmp',
                                              dir=os.path.dirname(os.path.abspath(path)))
        try:
            with os.fdopen(fd, 'wb') as handle:
                # Protocol 4, not HIGHEST_PROTOCOL: protocol 5 needs Python >= 3.8
                # and these files get read under whatever psana environment happens
                # to be loaded.
                pickle.dump(payload, handle, 4)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        except Exception:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
            raise

    # ------------------------------------------------------------------
    # Sample tags
    #
    # A cache can carry a sample name so that runs on different samples are not
    # stacked by accident. The tag is a label, not configuration: it changes none
    # of the numbers, so it is kept out of cache_config and setting or changing
    # it never makes a cache unusable. Set it on the controller (`sample`) before
    # caching, or afterwards with tag_run_caches.
    # ------------------------------------------------------------------

    def _normalize_sample(self, sample):
        """A sample tag with stray whitespace removed; None for no tag."""
        if sample is None:
            return None
        if not isinstance(sample, str):
            raise TypeError('A sample tag must be a string, got %r.' % (sample,))
        sample = sample.strip()
        return sample or None

    def _sample_for_new_cache(self, analysis_object, run, path):
        """
        The tag to write when a run is (re)cached: the controller's, or else the one
        already on disk, so that reprocessing does not silently drop a tag.
        """
        sample = self._normalize_sample(getattr(analysis_object, 'sample', None))
        previous = None
        if os.path.exists(path):
            try:
                previous = self._normalize_sample(self.load_run_cache(path).get('sample'))
            except Exception:
                previous = None
        if sample is None:
            if previous is not None:
                self._cache_status(analysis_object,
                                   'Run %s: keeping sample tag %r from the previous cache'
                                   % (run, previous))
            return previous
        if previous is not None and previous != sample:
            self._cache_status(analysis_object,
                               'Run %s: sample tag changed from %r to %r' % (run, previous, sample))
        return sample

    def tag_run_caches(self, analysis_object, experiment, tags, cache_dir=None):
        """
        Set the sample tag on existing run caches, without reprocessing them.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Supplies `cache_dir` and receives the status messages.
        experiment : spectroscopy_experiment
            Supplies the experiment id used in the cache filenames.
        tags : dict
            {sample: [runs]}. Use None as the sample to remove the tag from runs.
        cache_dir : str, optional
            Defaults to `analysis_object.cache_dir`.

        Returns
        -------
        dict
            {run: sample} for every cache rewritten.

        Raises
        ------
        ValueError
            If a run appears under more than one sample.
        FileNotFoundError
            If a run has no cache. Nothing is written in that case.
        """
        cache_dir = cache_dir or analysis_object.cache_dir
        wanted = {}
        for sample, runs in tags.items():
            sample = self._normalize_sample(sample)
            for run in ([runs] if np.isscalar(runs) else runs):
                run = int(run)
                if run in wanted and wanted[run] != sample:
                    raise ValueError('Run %d is listed under both %r and %r.'
                                     % (run, wanted[run], sample))
                wanted[run] = sample

        # Check every file before touching any, so a typo cannot leave half the
        # runs tagged.
        paths = {}
        for run in sorted(wanted):
            path = self.cache_path(analysis_object, run, cache_dir=cache_dir,
                                   experiment=experiment)
            if not os.path.exists(path):
                raise FileNotFoundError('No cache for run %d at %s; nothing was tagged.'
                                        % (run, path))
            paths[run] = path

        written = {}
        for run, path in paths.items():
            payload = self.load_run_cache(path)
            previous = self._normalize_sample(payload.get('sample'))
            if previous == wanted[run]:
                continue
            payload['sample'] = wanted[run]
            self._write_cache_payload(path, payload)
            written[run] = wanted[run]
            self._cache_status(analysis_object, 'Run %d: sample tag %r -> %r'
                               % (run, previous, wanted[run]))
        return written

    def check_samples(self, samples, allow_mixed_samples=False, expected=None, context='these runs'):
        """
        Refuse to combine runs tagged with different samples.

        Parameters
        ----------
        samples : dict
            {run: sample or None}.
        allow_mixed_samples : bool
            Combine anyway.
        expected : str, optional
            The controller's own `sample`, which the runs must also agree with.

        Returns
        -------
        str
            A warning about untagged runs, or '' if there is nothing to say.
        """
        expected = self._normalize_sample(expected)
        tagged = {run: sample for run, sample in samples.items() if sample is not None}
        names = set(tagged.values())
        if expected is not None:
            names.add(expected)
        if len(names) > 1 and not allow_mixed_samples:
            by_sample = {}
            for run, sample in sorted(tagged.items()):
                by_sample.setdefault(sample, []).append(run)
            raise ValueError(
                'Refusing to combine %s: they are tagged with different samples %s%s. '
                'Pick runs of one sample, fix the tags with tag_run_caches, or pass '
                'allow_mixed_samples=True if this is intended.'
                % (context, by_sample,
                   '' if expected is None else " while the controller's sample is %r" % expected))
        untagged = sorted(run for run, sample in samples.items() if sample is None)
        if untagged and names:
            return ('Runs %s have no sample tag and are being combined with %s; tag them '
                    'with tag_run_caches to have the sample checked.' % (untagged, sorted(names)))
        return ''

    def load_run_cache(self, path):
        """
        Read one cache file.

        Parameters
        ----------
        path : str
            Cache file to read.

        Returns
        -------
        dict
            The payload as written by `save_run_cache`.

        Raises
        ------
        ValueError
            If the file is not an XSpect run cache, or was written by a different
            cache version.
        """
        with open(path, 'rb') as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or 'version' not in payload:
            raise ValueError('%s is not an XSpect run cache file.' % path)
        if payload['version'] != _CACHE_VERSION:
            raise ValueError('%s was written by run cache version %s but this XSpect '
                             'expects version %s. Delete it and reprocess the run.'
                             % (path, payload['version'], _CACHE_VERSION))
        return payload

    def cache_entry_status(self, analysis_object, run, cache_dir='XSpect_processed',
                           experiment=None):
        """
        Decide whether one run's cache can be reused.

        Unlike `merge_run_caches` this reports rather than raises, so a driver can
        treat an unusable cache as a cache miss and reprocess the run.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Its current configuration is what the cache is checked against.
        run : int
            Run number.
        cache_dir : str, optional
            Directory holding the cache files (default 'XSpect_processed').
        experiment : spectroscopy_experiment, optional
            Supplies the experiment id for the filename.

        Returns
        -------
        tuple of (bool, str, str)
            Whether the cache is usable, its path, and the reason when it is not.
        """
        path = self.cache_path(analysis_object, run, cache_dir=cache_dir,
                               experiment=experiment)
        if not os.path.exists(path):
            return False, path, 'no cache file'
        try:
            payload = self.load_run_cache(path)
        except Exception as error:
            return False, path, str(error)
        if not payload.get('complete', False):
            return False, path, ('cached run is incomplete (%s of %s batches)'
                                 % (payload.get('n_batches'),
                                    payload.get('n_batches_expected')))
        differences = self.compare_cache_config(payload.get('config', {}),
                                                self.cache_config(analysis_object))
        if differences:
            return False, path, 'config differs: ' + '; '.join(differences)
        return True, path, 'ok'

    def _cached_shots_binned(self, batch):
        """
        Shots that landed in a bin, summed over both laser arms, for one cached batch.

        Counted on the first ROI, since every ROI bins the same shots. The bincount
        keys differ between the temporal (`epix_ROI_1_simultaneous_laser_reduced_bincount`)
        and scanvar (`epix_ROI_1_simultaneous_laser_scanvar_reduced_bincount`) analyses,
        so they are found by pattern rather than by name.
        """
        keys = [key for key in batch if key.startswith('epix_ROI_') and key.endswith('_bincount')
                and ('_simultaneous_laser' in key or '_xray_not_laser' in key)]
        if not keys:
            return 0.0
        def roi_number(key):
            """
            Parse the ROI index out of an `epix_ROI_<n>_...` attribute name.

            Parameters
            ----------
            key : str
                Attribute name starting with 'epix_ROI_'.

            Returns
            -------
            int
                The digits between 'epix_ROI_' and the next underscore, or 0 when
                they are not a number, so `min()` over mixed names still works.
            """
            number = key[len('epix_ROI_'):].split('_')[0]
            return int(number) if number.isdigit() else 0
        first = min(roi_number(key) for key in keys)
        return float(sum(np.nansum(batch[key]) for key in keys if roi_number(key) == first))

    def cache_inventory(self, analysis_object, experiment=None, cache_dir=None,
                        increment=None, method=None, sample=None, verbose=True):
        """
        List the run caches on disk and whether each can be used with the current setup.

        Works for the temporal (XESBatchAnalysisRotation) and scanvar
        (ScanAnalysis_1D_XES) caches alike. A run is usable when
        `cache_entry_status` accepts it, which is exactly when
        `primary_analysis_cached` and `merge_run_caches` would reuse it.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            The controller whose current configuration the caches are checked against.
        experiment : spectroscopy_experiment, optional
            Restricts the listing to this experiment's cache files. Without it every
            `*_RunNNNN.pkl` in `cache_dir` is listed.
        cache_dir : str, optional
            Defaults to `analysis_object.cache_dir`.
        increment, method : optional
            The batch size and per-batch method the caches should have been made
            with. Both are part of the cache config but are only set on the
            controller once an analysis has run, so pass them to check the caches
            in a fresh kernel. The controller itself is not modified.
        sample : str or list of str, optional
            List only runs tagged with this sample (or these samples). Use '' or
            None inside a list to include untagged runs.
        verbose : bool, optional
            Print the table, grouped by sample, and a summary (default True).

        Returns
        -------
        list of dict
            One row per cache file, sorted by sample and run, with `run`, `sample`
            (None if untagged), `batches`, `shots` (binned, both arms), `created`,
            `usable`, `reason` and `path`. The sample tag does not affect `usable`. Scanvar caches also
            carry `scanvar_bins`, the run's scan axis: runs only stack bin for bin
            when these match.
        """
        cache_dir = cache_dir or analysis_object.cache_dir
        if increment is not None or method is not None:
            analysis_object = copy.copy(analysis_object)
            if increment is not None:
                analysis_object.increment = increment
            analysis_object.cache_method = (method.__name__ if callable(method)
                                            else method or 'primary_analysis')

        if experiment is not None:
            prefix = self._cache_experiment_info(analysis_object, experiment).get(
                'experiment_id', 'experiment')
        else:
            prefix = '*'
        paths = sorted(glob.glob(os.path.join(cache_dir, prefix + '_Run[0-9][0-9][0-9][0-9]*.pkl')))

        rows = []
        for path in paths:
            try:
                payload = self.load_run_cache(path)
            except Exception as error:
                rows.append({'run': os.path.basename(path), 'sample': None, 'batches': None,
                             'shots': float('nan'), 'created': '', 'usable': False,
                             'reason': str(error), 'path': path})
                continue

            # judged from the file itself, so no experiment is needed to list a directory
            if not payload.get('complete', False):
                usable, reason = False, ('cached run is incomplete (%s of %s batches)'
                                         % (payload.get('n_batches'), payload.get('n_batches_expected')))
            else:
                differences = self.compare_cache_config(payload.get('config', {}),
                                                        self.cache_config(analysis_object))
                usable = not differences
                reason = 'ok' if usable else 'config differs: ' + '; '.join(differences)
            row = {'run': payload['run'],
                   'sample': self._normalize_sample(payload.get('sample')),
                   'batches': payload['n_batches'],
                   'shots': sum(self._cached_shots_binned(batch) for batch in payload['batches']),
                   'created': payload['created'], 'usable': usable,
                   'reason': '' if usable else reason, 'path': path}
            if payload['batches'] and 'scanvar_bins' in payload['batches'][0]:
                row['scanvar_bins'] = np.asarray(payload['batches'][0]['scanvar_bins'], dtype=float)
            rows.append(row)

        if sample is not None:
            wanted = {self._normalize_sample(name) for name in
                      ([sample] if isinstance(sample, str) else sample)}
            rows = [row for row in rows if row['sample'] in wanted]

        # Untagged runs last, unreadable files (whose run is a filename) at the end.
        rows.sort(key=lambda row: (row['sample'] is None, row['sample'] or '',
                                   not isinstance(row['run'], int), str(row['run']).zfill(8)))
        if verbose:
            self.print_cache_inventory(rows, cache_dir=cache_dir)
        return rows

    def print_cache_inventory(self, rows, cache_dir=None):
        """Print the rows from `cache_inventory` as a table, one block per sample."""
        if not rows:
            print('No matching run caches in %s.' % cache_dir)
            return
        scan = any('scanvar_bins' in row for row in rows)
        header = '%-6s %8s %12s %-20s %-7s ' % ('run', 'batches', 'shots', 'cached', 'usable')
        if scan:
            header += '%-24s ' % 'scan axis'
        header += 'reason'

        groups = []
        for row in rows:
            if not groups or groups[-1][0] != row['sample']:
                groups.append((row['sample'], []))
            groups[-1][1].append(row)

        for sample, group in groups:
            usable_runs = [row['run'] for row in group if row['usable']]
            print('Sample: %s - %d of %d usable: %s'
                  % (sample if sample is not None else '(untagged)',
                     len(usable_runs), len(group), usable_runs))
            print(header)
            print('-' * 110)
            for row in group:
                line = '%-6s %8s %12.0f %-20s %-7s ' % (
                    row['run'], row['batches'] if row['batches'] is not None else '-',
                    row['shots'], row['created'], row['usable'])
                if scan:
                    bins = row.get('scanvar_bins')
                    axis = ('%d steps %.4g-%.4g' % (bins.size, bins[0], bins[-1])
                            if bins is not None and bins.size else '-')
                    line += '%-24s ' % axis
                print(line + row['reason'][:45])
            print()

        usable_runs = [row['run'] for row in rows if row['usable']]
        print('%d of %d cached run(s) usable: %s' % (len(usable_runs), len(rows), usable_runs))

    def bin_uniques(self,run,key):
        """
        Bins unique values for a given key within a run.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        key : str
            The key for which unique values are to be binned.
        """
        vals = np.asarray(getattr(run,key), dtype=float)
        # a NaN scan value is a missing readback, not a setpoint
        run.scanvar_bins = np.unique(vals[np.isfinite(vals)])
        bins_centered, run.scanvar_indices = self.center_binning(vals, run.scanvar_bins)
        run.scanvar_indices = run.scanvar_indices - 1

        # setattr(run,'scanvar_indices',np.digitize(vals,bins_center))
        # setattr(run,'scanvar_bins',bins_center)

    def bin_scanvar(self, run, key, bins):
        """
        Bin a scan variable onto a fixed set of setpoints.

        bin_uniques derives the setpoints from the shots it is given, which is fine
        for a whole run but not for a shot batch: a batch of a step scan sees only
        one or two setpoints, so every batch would get a different axis, and one
        with a single setpoint breaks center_binning. Here the setpoints come from
        the caller (normally the whole run) and every batch shares them.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        key : str
            The key holding the per-shot scan variable.
        bins : array
            The scan setpoints, stored as `scanvar_bins`.

        Shots that are NaN or fall outside the setpoints get index -1, which the
        scanvar reductions skip.
        """
        vals = np.asarray(getattr(run, key), dtype=float)
        bins = np.asarray(bins, dtype=float)
        n_bins = bins.shape[0]
        run.scanvar_bins = bins

        if n_bins == 0:
            raise ValueError('No scan setpoints to bin %s onto.' % key)
        if n_bins == 1:
            indices = np.where(np.isclose(vals, bins[0]), 0, -1)
        else:
            bins_centered, indices = self.center_binning(vals, bins)
            indices = indices - 1
            indices[(indices < 0) | (indices >= n_bins)] = -1
        indices[~np.isfinite(vals)] = -1
        run.scanvar_indices = indices.astype(np.int64)

        run.update_status('Scan variable %s binned onto %d fixed setpoints, %d shots outside them'
                          % (key, n_bins, int(np.sum(run.scanvar_indices < 0))))

    def reduce_detector_1D(self, run, detector_key, axis1_key_bins, axis1_key_indices, average = True):
        """
        Reduce detector data over 1 dimension.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        axis1_bins : str
            The key corresponding to 1st dimension bins (e.g., time_bins)
        axis1_key_indices : str
            The key corresponding to the 1st dimension bin indices
        average : bool, optional
            Whether to average the reduced data (default is True)

        Notes
        -----
        `_bincount` is always as long as the bin axis, so it stays aligned with the
        reduced array and can be used to scale `_std`. `_std` is the per-shot spread
        within a bin and is NaN wherever a bin holds fewer than two shots, since a
        single shot carries no measurable spread. See reduce_detector_temporal for
        the error that belongs to the stored array.
        """
        detector = getattr(run, detector_key)
        axis1_bins = getattr(run, axis1_key_bins)
        axis1_indices = getattr(run, axis1_key_indices)

        n_bins = axis1_bins.shape[0]

        if len(detector.shape) < 2:
            reduced_array = np.zeros((n_bins))
        elif len(detector.shape) < 3:
            reduced_array = np.zeros((n_bins, detector.shape[1]))
        elif len(detector.shape) == 3:
            reduced_array = np.zeros((n_bins, detector.shape[1], detector.shape[2]))

        reduced_std = np.zeros_like(reduced_array)

        mask = (axis1_indices >= 0) & (axis1_indices < n_bins)
        axis1_indices = axis1_indices[mask]
        detector = detector[mask]

        counts = np.bincount(axis1_indices, minlength=n_bins)[:n_bins]
        np.add.at(reduced_array, axis1_indices, detector)
        if average:
            safe_counts = np.where(counts > 0, counts, 1)
            if reduced_array.ndim > 1:
                reduced_array /= safe_counts.reshape((n_bins,) + (1,) * (reduced_array.ndim - 1))
            else:
                reduced_array /= safe_counts
            reduced_array[counts == 0] = np.nan

        for i in np.arange(n_bins):
            if counts[i] > 1:
                reduced_std[i] = np.nanstd(detector[axis1_indices == i][:], axis = 0)
            else:
                reduced_std[i] = np.nan

        setattr(run, detector_key+'_'+axis1_key_bins.split('_')[0]+'_binned', reduced_array)
        setattr(run, detector_key+'_bincount', counts)
        setattr(run, detector_key+'_std',reduced_std)

        run.update_status('Detector %s binned in 1D (%s) into key: %s'%(detector_key, axis1_key_bins.split('_')[0], detector_key+'_'+axis1_key_bins.split('_')[0]+'_binned') )

    def reduce_detector_2D(self, run, detector_key, axis1_key_bins, axis1_key_indices, axis2_key_bins, axis2_key_indices, average=True):
        """
        Reduce detector data over 2 dimensions.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        axis1_bins : str
            The key corresponding to 1st dimension bins (e.g., time_bins)
        axis1_key_indices : str
            The key corresponding to the timing bin indices.
        axis2_bins : str
            The key corresponding to 2nd dimension bins (e.g., energy_bins)
        axis2_key_indices : str
            The key corresponding to the energy bin indices.
        average : bool, optional
            Whether to average the reduced data (default is True).
        """
        detector = getattr(run, detector_key)
        axis1_bins = getattr(run, axis1_key_bins)
        axis1_indices = getattr(run, axis1_key_indices)
        axis2_bins = getattr(run, axis2_key_bins)
        axis2_indices = getattr(run, axis2_key_indices)
        
        if len(detector.shape) < 2:
            reduced_array = np.zeros((axis1_bins.shape[0], axis2_bins.shape[0]))
        elif len(detector.shape) < 3:
            reduced_array = np.zeros((axis1_bins.shape[0], axis2_bins.shape[0], detector.shape[1]))
        elif len(detector.shape) == 3:
            reduced_array = np.zeros((axis1_bins.shape[0], axis2_bins.shape[0], detector.shape[1], detector.shape[2]))
        
        axis1_indices = getattr(run, axis1_key_indices)#digitized indices from detector
        axis2_indices = getattr(run, axis2_key_indices)#digitized indices from detector
        
        reduced_std = np.zeros_like(reduced_array)

        # Shots outside either axis (index -1 or n, including NaN readbacks) are dropped,
        # as in reduce_detector_1D: np.add.at wrapped -1 into the last bin and raised on n.
        in_range = ((axis1_indices >= 0) & (axis1_indices < axis1_bins.shape[0])
                    & (axis2_indices >= 0) & (axis2_indices < axis2_bins.shape[0]))
        axis1_indices = axis1_indices[in_range]
        axis2_indices = axis2_indices[in_range]
        detector = detector[in_range]
        
        unique_indices = np.column_stack((axis1_indices, axis2_indices))

        counts = np.zeros_like(reduced_array)
        for ii in np.arange(reduced_array.shape[0]):
            for jj in np.arange(reduced_array.shape[1]):
                mask = (axis1_indices == ii) & (axis2_indices == jj)
                n = int(np.sum(mask))
                # a single shot carries no measurable spread, as in reduce_detector_1D
                reduced_std[ii,jj] = np.nanstd(detector[mask], axis = 0) if n > 1 else np.nan
                counts[ii,jj] = n

        np.add.at(reduced_array, (unique_indices[:, 0], unique_indices[:, 1]), detector)
        
        setattr(run, detector_key+'_'+axis1_key_bins.split('_')[0]+'_'+axis2_key_bins.split('_')[0]+'_binned', reduced_array)
        setattr(run, detector_key+'_bincount', counts)
        setattr(run, detector_key+'_std',reduced_std)
        
        run.update_status('Detector %s binned in 2D (%s vs %s) into key: %s'%(detector_key, axis1_key_bins.split('_')[0], axis2_key_bins.split('_')[0], detector_key+'_'+axis1_key_bins.split('_')[0]+'_'+axis2_key_bins.split('_')[0]+'_binned') )
    
    def filter_shots(self, run,shot_mask_key, filter_key='ipm', threshold=1.0E4):
        """
        Filters shots based on a given threshold.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        shot_mask_key : str
            The key corresponding to the shot mask. An example being [xray,simultaneous,laser] for all x-ray shots
        filter_key : str, optional
            The key corresponding to the filter data (default is 'ipm'). 
        threshold : float, optional
            The threshold value for filtering (default is 1.0E4).
        So if we filter: xray,ipm,1E4 then X-ray shots will be filtered out if the ipm is below 1E4.
        """
        shot_mask=getattr(run,shot_mask_key)
        count_before=np.sum(shot_mask)
        filter_mask=getattr(run,filter_key)
        nan_mask = np.isnan(filter_mask)
        if isinstance(threshold, int) or isinstance(threshold, float):
            filtered_shot_mask=shot_mask * (filter_mask>threshold)* (~nan_mask)
        elif len(threshold) == 2:
            filtered_shot_mask=shot_mask * (filter_mask>threshold[0])* (filter_mask<threshold[1])* (~nan_mask)
        count_after=np.sum(filtered_shot_mask)
        setattr(run,shot_mask_key,filtered_shot_mask)
        
        if isinstance(threshold, int) or isinstance(threshold, float):
            run.update_status('Mask: %s has been filtered on %s by minimum threshold: %0.3f\nShots removed: %d' % (shot_mask_key,filter_key,threshold,count_before-count_after))
        elif len(threshold) == 2:
            run.update_status('Mask: %s has been filtered on %s by minimum threshold: %0.3f and maximum threshold: %0.3f\nShots removed: %d' % (shot_mask_key,filter_key,threshold[0], threshold[1],count_before-count_after))
    
    def filter_nan(self, run,shot_mask_key, filter_key='ipm'):
        """
        A specific filtering implementation for Nans due to various DAQ issues. 
        Filters out shots with NaN values in the specified filter.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        shot_mask_key : str
            The key corresponding to the shot mask.
        filter_key : str, optional
            The key corresponding to the filter data (default is 'ipm').
        """
        shot_mask=getattr(run,shot_mask_key)
        count_before=np.sum(shot_mask)
        filter_mask=getattr(run,filter_key)
        filtered_shot_mask=shot_mask * (~np.isnan(filter_mask))
        count_after=np.sum(filtered_shot_mask)
        setattr(run,shot_mask_key,filtered_shot_mask)
        run.update_status('Mask: %s has been filtered for NaN values of %s\nShots removed: %d' % (shot_mask_key,filter_key,count_before-count_after))

    
    def filter_detector_adu(self,run,detector,adu_threshold=3.0):
        """
        Filters is a misnomer compared to the other filter functions. 
        This sets detector pixel values below a threshold to 0.
        Specifically, to remove 0-photon noise from detectors. 

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector : str
            The key corresponding to the detector data.
        adu_threshold : float or list of float, optional
            The ADU threshold for filtering. Can be a single value or a range (default is 3.0).
        
        Returns
        -------
        np.ndarray
            The filtered detector data.
        """
        detector_images=getattr(run,detector)
        if isinstance(adu_threshold,list):
            detector_images_adu = detector_images * (detector_images > adu_threshold[0])
            detector_images_adu = detector_images_adu * (detector_images_adu < adu_threshold[1])
            run.update_status('Key: %s has been adu filtered by thresholds: %f,%f' % (detector,adu_threshold[0],adu_threshold[1]))
        else:
            detector_images_adu = detector_images * (detector_images > adu_threshold)
            run.update_status('Key: %s has been adu filtered by threshold: %f' % (detector,adu_threshold))

        setattr(run,detector,detector_images_adu)

        return detector_images_adu
        
    def purge_keys(self,run,keys):
        """
        Purges specific keys from the run to save memory.
        This is specifically to remove the epix key immediately after processing it from the hdf5 file.
        To avoid OOM. This is different than the purge all keys method which is used to purge many of the larger analysis steps.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        keys : list of str
            The list of keys to purge.
        """
        for detector_key in keys:
            setattr(run, detector_key, None)
            run.update_status(f"Purged key to save room: {detector_key}")

    def droplet_reconstruction(self, run, detector_key, detector_friendly_name, rois=None, shot_range = [0, None], transpose = False):
        """
        Will reconstruct detector images per shot from droplet analysis if contained in detector key of hdf5 file.
        If ROIs are specified - will only reconstruct ROI images per shot.
        If no ROIs are specified, will reconstruct full detector image per shot.
        """
        start = time.time()
        
        fh = h5py.File(run.run_file, 'r')
        
        try:
            detector_group = detector_key[0].split('/')[0]
    
            nDroplets_total = np.array(fh[detector_group]['droplet_nDroplets'])
            nDroplets = nDroplets_total[shot_range[0]:shot_range[1]]
    
            indx_start = np.nansum(nDroplets_total[0:shot_range[0]])
            indx_end = np.nansum(nDroplets_total[0:shot_range[1]])

            if transpose:
                cols = np.array(fh[detector_group]['var_droplet_sparse']['row'])[indx_start:indx_end]
                rows = np.array(fh[detector_group]['var_droplet_sparse']['col'])[indx_start:indx_end]
            else:
                cols = np.array(fh[detector_group]['var_droplet_sparse']['col'])[indx_start:indx_end]
                rows = np.array(fh[detector_group]['var_droplet_sparse']['row'])[indx_start:indx_end]
            data = np.array(fh[detector_group]['var_droplet_sparse']['data'])[indx_start:indx_end]

        except:
            pass

        rows_indx, cols_indx = rows - 1, cols - 1
        rows_indx, cols_indx = rows_indx.astype(int), cols_indx.astype(int)
        
        if rois != None:

            ROI_dict = {}

            for i, ROI in enumerate(rois):
                ROIstr = 'ROI_%i' % (i+1)
                ROI_len = ROI[1] - ROI[0]
                ROI_dict[ROIstr] = np.zeros((nDroplets.shape[0], 702, ROI_len))

                ndrops_ROI = np.zeros_like(nDroplets)

                ROImask = (cols_indx >= ROI[0]) & (cols_indx < ROI[1])

                rows_indx_ROI = rows_indx[ROImask]
                cols_indx_ROI = cols_indx[ROImask]
                data_ROI = data[ROImask]

                start_indx = 0
                for ii, ndrops in enumerate(nDroplets):
                    if ii == 0:
                        indices_per_shot = np.arange(ndrops)

                    else:
                        indices_per_shot = np.arange(start_indx, start_indx + ndrops, 1)

                    ndrops_ROI[ii] = np.sum(ROImask[start_indx:(start_indx + ndrops)])

                    if ndrops > 0:
                        start_indx = indices_per_shot[-1]+1

                start_indx = 0
                for iii, ndrops in enumerate(ndrops_ROI):
                    if iii == 0:
                        indices_per_shot = np.arange(ndrops)

                    else:
                        indices_per_shot = np.arange(start_indx, start_indx + ndrops, 1)

                    for j in indices_per_shot:
                        ROI_dict[ROIstr][iii, rows_indx_ROI[j], (cols_indx_ROI[j] - ROI[0])] = data_ROI[j]

                    if ndrops > 0:
                        start_indx = indices_per_shot[-1]+1

                setattr(run, f"{detector_friendly_name[0]}_{ROIstr}", ROI_dict[ROIstr])
                
        else:
            
            data_reconstructed = np.zeros((nDroplets.shape[0], 702, 766))

            start_indx = 0
            for i, ndrops in enumerate(nDroplets):
                if i == 0:
                    indices_per_shot = np.arange(ndrops)

                else:
                    indices_per_shot = np.arange(start_indx, start_indx + ndrops, 1)

                for j in indices_per_shot:
                    data_reconstructed[i, rows_indx[j], cols_indx[j]] = data[j]

                if ndrops > 0:
                    start_indx = indices_per_shot[-1]+1

            setattr(run, detector_friendly_name[0], data_reconstructed)

        end = time.time()
        run.update_status(f'Droplet reconstruction completed. Time: {end - start:.02f} seconds')
        
    
    def reduce_detector_shots(self, run, detector_key,reduction_function=np.sum,  purge=True,new_key=False):
        """
        Collapse the shot axis of a detector stack with a reduction function.

        Applies `reduction_function(detector, axis=0)` to `run.<detector_key>`,
        turning a (shots, rows, cols) stack into one image, or a (shots, pixels)
        array into one spectrum. `primary_analysis_static` uses it to sum every
        shot of a static XES run.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            Attribute holding the per-shot detector data.
        reduction_function : callable, optional
            NumPy-style reducer accepting `axis=0` (default np.sum).
        purge : bool, optional
            Set `run.<detector_key>` to None afterwards to free memory
            (default True).
        new_key : bool, optional
            Store the result as `<detector_key>_summed` instead of overwriting
            `<detector_key>` (default False).

        Notes
        -----
        With the defaults `new_key=False, purge=True` the result is written to
        `<detector_key>` and then immediately replaced by None, so nothing
        survives. Callers that reduce in place must pass `purge=False`, as the
        controller does.
        """
        detector = getattr(run, detector_key)
        reduced_data=reduction_function(detector,axis=0)
        run.update_status(f"Reduced detector by shots: {detector_key} with number of shots: {np.shape(detector)}")
        if new_key:
            target_key=f"{detector_key}_summed"
        else:
            target_key=detector_key
        setattr(run, target_key, reduced_data)
        if purge:
            setattr(run, detector_key,None)
            run.update_status(f"Purged key to save room: {detector_key}")

    def apply_roi(self, run, detector_key, shot_range = [0, None], rois = [[0, None]], combine = True):
        """
        Cut pixel-column ROIs out of a detector stack into `<detector_key>_ROI_<n>`.

        ROIs are [start, stop) ranges along the last axis of `run.<detector_key>`.
        With `combine=True` every range is OR'd into one boolean column mask and
        the selected columns are stored together, side by side, as
        `<detector_key>_ROI_1`; `shot_range` is honored only for 3D data. With
        `combine=False` each ROI is stored separately as `<detector_key>_ROI_1`,
        `_ROI_2`, ... in list order, which requires 3D (shots, rows, cols) data.
        The source key is left in place; the controller calls this on the `epix`
        stack right after `load_run_key_delayed`.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            Attribute holding the detector data, for example 'epix'.
        shot_range : list, optional
            [first, stop) shots to keep (default [0, None], all shots).
        rois : list of lists, optional
            Column ranges [start, stop) (default [[0, None]], the full width).
        combine : bool, optional
            Merge the ROIs into a single key (default True).

        Notes
        -----
        When `combine=False` and an ROI ends in None, that list entry is
        overwritten in place with `detector.shape[1] - 1` after slicing, so the
        caller's `rois` list is mutated.
        """
        detector = getattr(run, detector_key)
        if combine:
            
            roi_combined = [rois[0][0], rois[-1][1]]  # Combined ROI spanning the first and last ROI
            mask = np.zeros(detector.shape[-1], dtype=bool)
            for roi in rois:
                mask[roi[0]:roi[1]] = True
            if detector.ndim==3:
                masked_data = detector[shot_range[0]:shot_range[1], :, :][:, :, mask]
            elif detector.ndim==2:
                masked_data = detector[:, mask]
            elif detector.ndim==1:
                masked_data = detector[mask]
            roi_indices = ', '.join([f"{roi[0]}-{roi[1]}" for roi in rois])
            run.update_status(f"Applied ROIs to detector: {detector_key} with combined ROI indices: {roi_indices}")
            setattr(run, f"{detector_key}_ROI_1", masked_data)
        else:
            for idx, roi in enumerate(rois):
                # print(roi)
                data_chunk = detector[shot_range[0]:shot_range[1], :, roi[0]:roi[1]]
                
                if roi[1] is None:
                    roi[1] = detector.shape[1] - 1
                    
                run.update_status(f"Applied ROIs to detector: {detector_key} with ROI: {roi[0]}, {roi[1]}")
                # print(data_chunk.shape)
                setattr(run, f"{detector_key}_ROI_{idx+1}", data_chunk)
        
    
    def reduce_detector_spatial(self, run, detector_key, shot_range=[0, None], rois=[[0, None]], reduction_function=np.sum,  purge=True, combine=True):
        """
        Reduces the spatial dimension of detector data based on specified ROIs.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        shot_range : list, optional
            The range of shots to consider (default is [0, None]).
        rois : list of lists, optional
            The list of ROIs (regions of interest) as pixel ranges (default is [[0, None]]).
        reduction_function : function, optional
            The function to apply for reduction (default is np.sum).
        purge : bool, optional
            Whether to purge the original detector data after reduction (default is True).
        combine : bool, optional
            Whether to combine ROIs (default is True).
        """
        detector = getattr(run, detector_key)
        if combine:
            
            roi_combined = [rois[0][0], rois[-1][1]]  # Combined ROI spanning the first and last ROI
            mask = np.zeros(detector.shape[-1], dtype=bool)
            for roi in rois:
                mask[roi[0]:roi[1]] = True
            if detector.ndim==3:
                masked_data = detector[shot_range[0]:shot_range[1], :, :][:, :, mask]
            elif detector.ndim==2:
                masked_data = detector[:, mask]
            elif detector.ndim==1:
                masked_data = detector[mask]
            reduced_data = reduction_function(masked_data, axis=-1)
            roi_indices = ', '.join([f"{roi[0]}-{roi[1]}" for roi in rois])
            run.update_status(f"Spatially reduced detector: {detector_key} with combined ROI indices: {roi_indices}")
            setattr(run, f"{detector_key}_ROI_1", reduced_data)
        else:
            for idx, roi in enumerate(rois):
                data_chunk = detector[shot_range[0]:shot_range[1], roi[0]:roi[1]]
                reduced_data = reduction_function(data_chunk, axis = -1)
            if roi[1] is None:
                roi[1] = detector.shape[1] - 1
                run.update_status(f"Spatially reduced detector: {detector_key} with ROI: {roi[0]}, {roi[1]}")
                setattr(run, f"{detector_key}_ROI_{idx+1}", reduced_data)
        if purge:
            #pass
            setattr(run, detector_key,None)
            #delattr(run, detector_key)
            #del run.detector_key
            run.update_status(f"Purged key after spatial reduction to save room: {detector_key}")

    def time_binning(self,run,bins,lxt_key='lxt_ttc',fast_delay_key='encoder',tt_correction_key='time_tool_correction'):
        """
        Bins data in time based on specified bins. Units in picoseconds.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        bins : array-like
            The bins to use for time binning.
        lxt_key : str, optional
            The key for the laser time delay data (default is 'lxt_ttc').
        fast_delay_key : str, optional
            The key for the fast delay data (default is 'encoder').
        tt_correction_key : str, optional
            The key for the time tool correction data (default is 'time_tool_correction').
        """

        # Check magnitude of timing data by taking mean of absolute value of array and comparing to threshold.
        a = np.nanmean(np.absolute(getattr(run, lxt_key)))
        b = np.nanmean(np.absolute(getattr(run, fast_delay_key)))
        c = np.nanmean(np.absolute(getattr(run, tt_correction_key)))
        if not all(x > 0.001 for x in [a, b, c]):
            run.update_status('------Timing data values are either very small or zero. Confirm the units and keys are correct-----\n-----Mean abs value of: lxt_key: %f, fast_delay: %f, tt_correction: %f -----' % (a, b, c))
        # Generate delays, time_bins and binning
        delays = np.array(getattr(run,lxt_key)*(1e12)).flatten() + np.array(getattr(run,fast_delay_key)).flatten()  + np.array(getattr(run,tt_correction_key)).flatten()

        run.delays=delays
        run.time_bins=bins
        run.time_bins_centered, run.timing_bin_indices = self.center_binning(delays, run.time_bins)
        run.timing_bin_indices = run.timing_bin_indices - 1
        
        run.update_status('Generated timing bins from %f to %f in %d steps.' % (np.min(bins),np.max(bins),len(bins)))

    def center_binning(self, data2bin, binlist):
        """
        np.digitize will take a list of bins and bin an array using the list as bin edges.
        This function takes a list of bins (for example, time or energy) and creates a new set 
        of bin edges such that the given binlist (that will become time or energy axis)
        represents central values of the bins and then bin the desired data that way
        
        Parameters
        ----------
        data2bin : array
            Array of data to bin (delay or energy data)
        binlist : array
            The desired set of bins you want to bin the data over
        """
        bin_addon = (binlist[-1] - binlist[-2])/2
        binlist_expanded = np.append(binlist, binlist[-1] + bin_addon)
        binlist_centered = np.empty_like(binlist_expanded)

        for ii in np.arange(binlist.shape[0]):
            if ii == 0:
                binlist_centered[ii] = binlist_expanded[ii] - (binlist_expanded[ii+1] - binlist_expanded[ii])/2
            else:
                binlist_centered[ii] = binlist_expanded[ii] - (binlist_expanded[ii] - binlist_expanded[ii-1])/2

                binlist_centered[-1] = binlist_expanded[-1]

        data_binned = np.digitize(data2bin, bins = binlist_centered)

        return binlist_centered, data_binned
        
    def union_shots(self, run, detector_key, filter_keys,new_key=True):
        """
        Combines shots across multiple filters into a single array. 
        So union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        means go through the timing_bin_indices and find the ones that correspond to X-rays and laser shots.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        filter_keys : list of str
            The list of filter keys to combine.
        """
        detector = getattr(run, detector_key)
        
        if isinstance(filter_keys, list):
            mask = np.logical_and.reduce([getattr(run, k) for k in filter_keys])
        else:
            mask = getattr(run, filter_keys)
        filtered_detector = detector[mask]
        if new_key:
            target_key=detector_key + '_' + '_'.join(filter_keys)
        else:
            target_key=detector_key
        setattr(run, target_key, filtered_detector)
        run.update_status('Shots (%d) combined for detector %s on filters: %s and %s into %s'%(np.sum(mask), detector_key, filter_keys[0],filter_keys[1],target_key))
        
    def separate_shots(self, run, detector_key, filter_keys):
        """
        Separates shots into different datasets based on filters.
        separate_shots(f,'epix_ROI_1',['xray','laser']) means find me the epix_ROI_1 images in shots that were X-ray but NOT laser.
        If you wanted the inverse you would switch the order of the filter_keys.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        filter_keys : list of str
            The list of filter keys to separate.
        """
        detector = getattr(run, detector_key)
        if isinstance(filter_keys, list):
            mask1 = getattr(run, filter_keys[0])
            mask2 = np.logical_not(getattr(run, filter_keys[1]))
            mask = np.logical_and(mask1, mask2)
        else:
            mask = getattr(run, filter_keys)
        filtered_detector = detector[mask]
        setattr(run, detector_key + '_' +filter_keys[0]+'_not_'+filter_keys[1], filtered_detector)
        run.update_status('Shots (%d) separated for detector %s on filters: %s and %s into %s'%(np.sum(mask),detector_key,filter_keys[0],filter_keys[1],detector_key + '_' +filter_keys[0]+'_not_'+filter_keys[1]))
    
    def reduce_detector_temporal(self, run, detector_key, timing_bin_key_indices,average=False):
        """
        Reduces the temporal dimension of detector data based on timing bins.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        timing_bin_key_indices : str
            The key corresponding to the timing bin indices.
        average : bool, optional
            Whether to average the data within each bin (default is False).

        Notes
        -----
        Three statistics keys come out alongside `_time_binned`:

        `_bincount`
            Shots per bin. Always as long as `run.time_bins`, so it stays aligned
            with the reduced array even when the outer bins are empty.
        `_std`
            Per-shot spread within the bin, i.e. the scatter of one shot about the
            bin mean. NaN wherever a bin holds fewer than two shots: a single shot
            carries no measurable spread, and leaving it at 0 would hand that bin
            infinite weight downstream.
        `_err`
            The error on the array actually stored in `_time_binned`. With
            `average=False` the stored value is a sum over n shots, so the error is
            `_std*sqrt(n)`; with `average=True` it is a mean, so the error is
            `_std/sqrt(n)`. Use this key rather than `_std` when putting error bars
            on the reduced data - `_std` describes a single shot, not the bin.

        The same distinction applies to reduce_detector_1D. The 2D variants further
        down this module still report `_std` only.
        """
        detector = getattr(run, detector_key)
        indices = getattr(run, timing_bin_key_indices)
        expected_length = len(run.time_bins)
        if len(detector.shape) < 2:
            reduced_array = np.zeros((expected_length))
        elif len(detector.shape) < 3:
            reduced_array = np.zeros((expected_length, detector.shape[1]))
        elif len(detector.shape) == 3:
            reduced_array = np.zeros((expected_length, detector.shape[1], detector.shape[2]))
        reduced_std = np.zeros_like(reduced_array)

        counts = np.bincount(indices, minlength=expected_length)[:expected_length]
        np.add.at(reduced_array, indices, detector)
        if average:
            safe_counts = np.where(counts > 0, counts, 1)
            reduced_array /= safe_counts.reshape((expected_length,) + (1,) * (reduced_array.ndim - 1))
            reduced_array[counts == 0] = np.nan

        for i in np.arange(expected_length):
            if counts[i] > 1:
                reduced_std[i] = np.nanstd(detector[indices == i][:], axis = 0)
            else:
                reduced_std[i] = np.nan

        # Error on the stored array: the sum of n shots scales the per-shot spread up
        # by sqrt(n), the mean of n shots scales it down by sqrt(n).
        scale = np.sqrt(np.where(counts > 0, counts, np.nan))
        if average:
            scale = 1.0 / scale
        reduced_err = reduced_std * scale.reshape((expected_length,) + (1,) * (reduced_std.ndim - 1))

        setattr(run, detector_key+'_time_binned', reduced_array)
        setattr(run, detector_key+'_bincount', counts)
        setattr(run, detector_key+'_std',reduced_std)
        setattr(run, detector_key+'_err',reduced_err)
        run.update_status('Detector %s binned in time into key: %s from detector shape: %s to reduced shape: %s. Shots per bin: %d to %d'%(detector_key,detector_key+'_time_binned', detector.shape,reduced_array.shape, counts.min(), counts.max()) )
    def patch_pixels(self,run,detector_key,  mode='average', patch_range=4, deg=1, poly_range=6,axis=1):
        """
        Patches multiple pixels in detector data.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        mode : str, optional
            The mode of patching ('average', 'polynomial', or 'interpolate').
        patch_range : int, optional
            The range around the pixel to use for patching (default is 4).
        deg : int, optional
            The degree of the polynomial for polynomial patching (default is 1).
        poly_range : int, optional
            The range of pixels to use for polynomial or interpolation patching (default is 6).
        axis : int, optional
            The axis along which to apply the patching (default is 1).
        """
        for pixel in self.pixels_to_patch:
            self.patch_pixel(run,detector_key,pixel,mode,patch_range,deg,poly_range,axis=axis)


    def patch_pixel(self, run, detector_key, pixel, mode='average', patch_range=4, deg=1, poly_range=6, axis=1):
        """
        EPIX detector pixel patching.
        TODO: extend to patch regions instead of per pixel.
        Parameters
        ----------
        data : array_like
            Array of shots
        pixel : integer
            Pixel point to be patched
        mode : string
            Determines which mode to use for patching the pixel. Averaging works well.
        patch_range : integer
            Pixels away from the pixel to be patched to be used for patching. Needed if multiple pixels in a row are an issue.
        deg : integer
            Degree of polynomial if polynomial patching is used.
        poly_range : integer
            Number of pixels to include in the polynomial or interpolation fitting
        Returns
        -------
        float
            The original data with the new patch values.
        """
        data = getattr(run, detector_key)

        def get_neighbor_values(data, pixel, patch_range, axis):
            """
            Slice the pixels within `patch_range` of `pixel` along `axis`.

            The window [pixel - patch_range, pixel + patch_range] is clipped to the
            array bounds, so it is shorter near an edge, and it includes the pixel
            being patched. Every other axis is kept whole.

            Returns
            -------
            ndarray
                View of `data` restricted to the window along `axis`.
            """
            axis_slice = [slice(None)] * data.ndim
            start_index = max(pixel - patch_range, 0)
            end_index = min(pixel + patch_range + 1, data.shape[axis])
            axis_slice[axis] = slice(start_index, end_index)
            return data[tuple(axis_slice)]

        def patch_value_average(data, pixel, patch_range, axis):
            """
            Replacement value for `pixel`: the mean of its neighbor window.

            Averages `get_neighbor_values` over the patched axis, so the bad pixel's
            own value is part of the mean. Returns an array shaped like `data` with
            `axis` removed, for example one value per shot for a (shots, pixels)
            stack.
            """
            neighbor_values = get_neighbor_values(data, pixel, patch_range, axis)
            neighbor_values = np.moveaxis(neighbor_values, axis, 0)
            new_val = np.mean(neighbor_values, axis=0)
            return new_val

        def patch_value_polynomial(data, pixel, patch_range, poly_range, deg, axis):
            """
            Replacement value for `pixel` from a weighted polynomial fit of neighbors.

            Fits a degree-`deg` polynomial over the window
            pixel +/- (patch_range + poly_range) and evaluates it at `pixel`. The
            patched axis is moved to the front and one `np.polyfit` call is made per
            index along the next axis (one per shot for (shots, pixels) data with
            `axis=1`); for a 3D stack each call fits all remaining columns at once.
            The outermost `patch_range` points on each side carry weight 1 while the
            central `2*poly_range + 1` points, `pixel` included, are down-weighted to
            0.001, so the fit is set by the flanks. The x grid is not clipped to the
            array, so a pixel closer than `patch_range + poly_range` to an edge makes
            `np.polyfit` raise on mismatched lengths.

            Returns
            -------
            ndarray
                Fitted values, shaped like `data` with `axis` removed.
            """
            patch_x = np.arange(pixel - patch_range - poly_range, pixel + patch_range + poly_range + 1)
            patch_range_weights = np.ones(len(patch_x))
            patch_range_weights[patch_range:-patch_range] = 0.001

            neighbor_values = get_neighbor_values(data, pixel, patch_range + poly_range, axis)
            neighbor_values = np.moveaxis(neighbor_values, axis, 0)

            new_vals = []
            for idx in range(neighbor_values.shape[1]): 
                ys = neighbor_values[:, idx]
                coeffs = np.polyfit(patch_x, ys, deg, w=patch_range_weights)
                new_vals.append(np.polyval(coeffs, pixel))
            return np.array(new_vals)

        def patch_value_interpolate(data, pixel, patch_range, poly_range, axis):
            """
            Replacement value for `pixel` from a quadratic spline through its neighbors.

            Builds `scipy.interpolate.interp1d(kind='quadratic')` over the window
            pixel +/- (patch_range + poly_range), one per index along the axis that
            follows the patched axis once that is moved to the front, and evaluates
            it at `pixel`. Because `pixel` is itself one of the nodes, the
            interpolant reproduces its existing value there (to floating-point
            precision), so this mode does not in practice alter the data. It only
            works when each such slice is 1D, i.e. for 2D `data`: on a 3D stack
            `interp1d` interpolates along the last axis of the slice and raises
            `ValueError` on the length mismatch. Like the polynomial mode, the x grid
            is not clipped, so pixels near an edge raise on mismatched lengths.

            Returns
            -------
            ndarray
                Interpolated values, shaped like `data` with `axis` removed.
            """
            patch_x = np.arange(pixel - patch_range - poly_range, pixel + patch_range + poly_range + 1)
            neighbor_values = get_neighbor_values(data, pixel, patch_range + poly_range, axis)
            neighbor_values = np.moveaxis(neighbor_values, axis, 0)

            new_vals = []
            for idx in range(neighbor_values.shape[1]):
                ys = neighbor_values[:, idx]
                interp_func = interp1d(patch_x, ys, kind='quadratic')
                new_vals.append(interp_func(pixel))
            return np.array(new_vals)

        if mode == 'average':
            new_val = patch_value_average(data, pixel, patch_range, axis)
        elif mode == 'polynomial':
            new_val = patch_value_polynomial(data, pixel, patch_range, poly_range, deg, axis)
        elif mode == 'interpolate':
            new_val = patch_value_interpolate(data, pixel, patch_range, poly_range, axis)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        patch_slice = [slice(None)] * data.ndim
        patch_slice[axis] = pixel
        data[tuple(patch_slice)] = new_val

        setattr(run, detector_key, data)
        run.update_status(f"Detector {detector_key} pixel {pixel} patched. Old value.")
    
    def patch_pixels_1d(self,run,detector_key,  mode='average', patch_range=4, deg=1, poly_range=6):
        """
        Patches multiple pixels in 1D detector data.

        Parameters
        ----------
        run : spectroscopy_run
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        mode : str, optional
            The mode of patching ('average', 'polynomial', or 'interpolate').
        patch_range : int, optional
            The range around the pixel to use for patching (default is 4).
        deg : int, optional
            The degree of the polynomial for polynomial patching (default is 1).
        poly_range : int, optional
            The range of pixels to use for polynomial or interpolation patching (default is 6).
        """
        for pixel in self.pixels_to_patch:
            self.patch_pixel_1d(run,detector_key,pixel,mode,patch_range,deg,poly_range)
    def patch_pixel_1d(self, run, detector_key, pixel, mode='average', patch_range=4, deg=1, poly_range=6):
        """
        EPIX detector pixel patching.
        TODO: extend to patch regions instead of per pixel.
        Parameters
        ----------
        data : array_like
            Array of shots
        pixel : integer
            Pixel point to be patched
        mode : string
            Determined which mode to use for patching the pixel. Averaging works well.
        patch_range : integer
            pixels away from the pixel to be patched to be used for patching. Needed if multiple pixels in a row are an issue.
        deg : integer
            Degree of polynomial if polynomial patching is used.
        poly_range : integer
            Number of pixels to include in the polynomial or interpolation fitting
        Returns
        -------
        float
            The original data with the new patch values.
        """
        data = getattr(run, detector_key)
        if mode == 'average':
            neighbor_values = data[:, pixel - patch_range:pixel + patch_range + 1]
            data[:, pixel] = np.sum(neighbor_values, axis=1) / neighbor_values.shape[1]
        elif mode == 'polynomial':
            patch_x = np.arange(pixel - patch_range - poly_range, pixel + patch_range + poly_range + 1, 1)
            patch_range_weights = np.ones(len(patch_x))
            patch_range_weights[pixel - patch_range - poly_range:pixel + patch_range + poly_range] = 0.001
            coeffs = np.polyfit(patch_x, data[pixel - patch_range - poly_range:pixel + patch_range + poly_range + 1], deg,
                                w=patch_range_weights)
            data[pixel, :] = np.polyval(coeffs, pixel)
        elif mode == 'interpolate':
            patch_x = np.arange(pixel - patch_range - poly_range, pixel + patch_range + poly_range + 1, 1)
            interp = interp1d(patch_x, data[pixel - patch_range - poly_range:pixel + patch_range + poly_range + 1, :],
                              kind='quadratic')
            data[pixel, :] = interp(pixel)
        setattr(run,detector_key,data)
        run.update_status('Detector %s pixel %d patched in mode %s'%(detector_key, pixel,mode ))
        


class _AttrBag:
    """
    Scratch attribute holder for combining a subset of the data without writing to
    the real analysis object. Status messages are forwarded to the object it shadows,
    so nothing is lost.
    """
    def __init__(self, parent):
        """
        Wrap `parent` so status messages can be forwarded to it.

        Sets `_parent` to the shadowed analysis object. Every other attribute is
        whatever `combine_runs` later sets on the bag through `setattr`.
        """
        self._parent = parent

    def update_status(self, update):
        """
        Forward a status message to the shadowed object's `update_status`.

        Parameters
        ----------
        update : str
            The status message.
        """
        self._parent.update_status(update)


class XESAnalysis(SpectroscopyAnalysis):
    """
    X-ray emission spectroscopy (XES) steps on top of `SpectroscopyAnalysis`.

    Adds what an XES run needs beyond the generic filtering and binning: area
    normalization of binned spectra (`normalize_xes`), a von Hamos energy axis
    from the pixel geometry (`make_energy_axis`), binning onto an arbitrary
    scan variable (`reduce_det_scanvar`), and the aggregation of shot batches
    into run-level results with pooled errors (`pool_batch_statistics`,
    `combine_runs`, `combine_runs_cumulative`, `combine_scanvar_batches`,
    `combine_rixs_batches`, `merge_run_caches`). The RIXS controllers also
    run their per-batch pass through this class. Controllers create a fresh
    instance per shot batch; post-processing and visualization also
    instantiate it directly.

    Attributes
    ----------
    xes_line : str
        Emission line label used as the default energy-axis name, so
        `make_energy_axis` stores `<xes_line>_energy` on the run when no
        `name` is passed (default 'kbeta').
    """
    def __init__(self,xes_line='kbeta'):
        """
        Create an XES analysis helper.

        Sets `xes_line`, the only state the instance carries. `make_energy_axis`
        uses it as the default attribute prefix, storing `<xes_line>_energy` on
        the run when no `name` is given.

        Parameters
        ----------
        xes_line : str, optional
            Emission line label (default 'kbeta').
        """
        self.xes_line=xes_line
        pass
    def normalize_xes(self,run,detector_key,pixel_range=[0,-1]):
        """
        Normalize XES data by summing the signal over a specified pixel range.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        pixel_range : list of int, optional
            The pixel range to sum over for normalization (default is [300, 550]).

        Notes
        -----
        Area normalization divides by a row sum built from the same shots as the
        numerator, so the two are correlated and the error does not simply scale by
        1/row_sum. The dominant shot-to-shot term here is X-ray intensity jitter,
        which normalization cancels, so propagating the raw `_std` that way
        overstates the noise on the normalized spectrum.

        If a `_norm_std` key is present - the spread of the per-shot *normalized*
        spectra, which carries that cancellation already - `_normalized_std` is built
        from it as `_norm_std/sqrt(N)`. Otherwise it falls back to the naive
        `_std/row_sum` and says so in the run status, so the weaker estimate is never
        mistaken for the good one.
        """
        detector = getattr(run, detector_key)

        row_sum = np.nansum(detector[:, pixel_range[0]:pixel_range[1]], axis=1)
        normed_main = np.divide(detector, row_sum[:,np.newaxis])
        setattr(run, detector_key+'_normalized', normed_main)

        norm_std = getattr(run, detector_key + '_norm_std', None)
        counts = getattr(run, detector_key + '_bincount', None)
        if norm_std is not None and counts is not None:
            n = np.where(np.asarray(counts) > 1, counts, np.nan)
            setattr(run, detector_key + '_normalized_std', norm_std / np.sqrt(n)[:, np.newaxis])
        elif hasattr(run, detector_key + '_err') or hasattr(run, detector_key + '_std'):
            # _err is the error on the stored (summed) spectrum; _std is the per-shot
            # spread, sqrt(shots) too small for a sum, so it is only the last resort
            err_key = detector_key + ('_err' if hasattr(run, detector_key + '_err') else '_std')
            err = np.asarray(getattr(run, err_key), dtype=float)
            setattr(run, detector_key + '_normalized_std', np.divide(err, row_sum[:,np.newaxis]))
            note = ', which ignores the correlation with the normalizer and overstates the noise'
            if err_key.endswith('_std'):
                note = ', which is a per-shot spread and so too small by sqrt(shots) for a summed spectrum'
            run.update_status('No %s_norm_std available; %s_normalized_std falls back to %s/row_sum%s.' % (detector_key, detector_key, err_key, note))
    def make_energy_axis(self, run, energy_axis_length, A, R, mm_per_pixel=0.05, d=0.895, name=None):
        """
        Determination of energy axis by pixels and crystal configuration

        Parameters
        ----------
        A : float
            The detector to vH distance (mm) and can roughly float. This will affect the spectral offset.
        R : float
            The vH crystal radii (mm) and should not float. This will affect the spectral stretch.
        pixel_array : array-like
            Array of pixels to determine the energy of.
        d : float
            Crystal d-spacing. To calculate, visit: spectra.tools/bin/controller.pl?body=Bragg_Angle_Calculator

        """
        pix = mm_per_pixel
        gl = np.arange(energy_axis_length, dtype=np.float64)
        gl *= pix
        ll = gl / 2 - (np.amax(gl) - np.amin(gl)) / 4
        factor = 1.2398e4
        xaxis = factor / (2.0 * d * np.sin(np.arctan(R / (ll + A))))

        if name is not None:
            setattr(run, name+'_energy', xaxis)
        else:
            name = self.xes_line
            setattr(run,name+'_energy',xaxis)
        run.update_status('XES energy axis generated for %s'%(name))

    def reduce_det_scanvar(self, run, detector_key, scanvar_key, scanvar_bins_key):
        """
        Reduce detector data by binning according to an arbitrary scan variable.
    
        This method bins the detector data based on a specified scan variable and its corresponding bins. 
        The result is stored in the `run` object under a new attribute.
    
        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data within the run object.
        scanvar_key : str
            The key corresponding to the scan variable indices.
        scanvar_bins_key : str
            The key corresponding to the scan variable bins.
    
        Returns
        -------
        None
            The reduced data is stored in the `run` object with the key formatted as `{detector_key}_scanvar_reduced`.
            Three further keys describe the shot statistics within each bin:
            `_scanvar_reduced_bincount` (shots per bin), `_scanvar_reduced_std`
            (per-pixel standard deviation over the shots in the bin, as in
            reduce_detector_temporal and reduce_detector_1D) and
            `_scanvar_reduced_spectrum_std` (standard deviation of the spatially
            summed per-shot spectra).

            Use the spectrum_std key to put errors on the spatially reduced spectra:
            the stored spectrum is a sum over the shots in a bin, so its error is
            spectrum_std*sqrt(bincount). Adding the per-pixel std in quadrature
            across the ROI width instead understates that error wherever shot-to-shot
            intensity fluctuations are correlated across the emission line.
        """

        detector = getattr(run, detector_key)

        scanvar_indices = getattr(run, scanvar_key)  # Shape: (shots,)
        scanvar_bins=getattr(run, scanvar_bins_key)

        n_bins = len(scanvar_bins)  # Number of bins

        # (n_bins, *detector.shape[1:]) so 1D keys such as ipm bin the same way as ROI stacks
        reduced_array = np.zeros((n_bins,) + detector.shape[1:])

        # Shot statistics per bin. per_shot_spectra matches the spatial reduction that
        # the controller applies to reduced_array, so its std propagates directly.
        # A 1D key has no spatial axis to sum, so its per-shot value is the spectrum.
        reduced_std = np.zeros_like(reduced_array)
        per_shot_spectra = np.nansum(detector, axis=-1) if detector.ndim > 1 else detector
        spectrum_std = np.zeros((n_bins,) + per_shot_spectra.shape[1:])
        counts = np.zeros(n_bins, dtype=np.int64)

        # Accumulate the images bin by bin. Shots with index -1 lie outside the
        # setpoints (see bin_scanvar) and match no bin, so they are skipped; they used
        # to go through np.add.at, which wraps -1 silently into the last bin. Pulling
        # out one bin at a time also keeps the copy of the ROI stack to one bin's worth.
        for i in np.arange(n_bins):
            mask = (scanvar_indices == i)
            counts[i] = np.sum(mask)
            if counts[i] > 0:
                shots_in_bin = detector[mask]
                reduced_array[i] = np.sum(shots_in_bin, axis = 0)
            if counts[i] > 1:
                reduced_std[i] = np.nanstd(shots_in_bin, axis = 0)
                spectrum_std[i] = np.nanstd(per_shot_spectra[mask], axis = 0)
            else:
                # a single shot (or none) gives no usable spread
                reduced_std[i] = np.nan
                spectrum_std[i] = np.nan

        # Store the reduced_array in the object, replace 'key_name' with the actual key
        setattr(run,  f"{detector_key}_scanvar_reduced", reduced_array)
        setattr(run,  f"{detector_key}_scanvar_reduced_bincount", counts)
        setattr(run,  f"{detector_key}_scanvar_reduced_std", reduced_std)
        setattr(run,  f"{detector_key}_scanvar_reduced_spectrum_std", spectrum_std)

        # Update status
        run.update_status(f'Detector binned by scan variable into key: {detector_key}_scanvar_reduced. Shots per bin: {counts.min()} to {counts.max()}')

    def pool_batch_statistics(self, runs, data_key, std_key, count_key, norm_std_key=None):
        """
        Sum a time-binned quantity over shot batches and pool their shot statistics.

        Each batch stores a sum over the shots that landed in each bin, together with
        the per-shot spread within that bin and the shot count. Batches are disjoint
        sets of shots, so the sums add directly and the per-shot spreads pool as a
        weighted average of variances:

            N_i     = sum_m n_mi
            sig^2_i = sum_m n_mi sig^2_mi / sum_m (n_mi-1)    (sig_mi: ddof=0 spread of batch m)
            err_i   = sig_i * sqrt(N_i)

        Adding the batch spreads in quadrature instead - sqrt(sum_m sig^2_mi) - gives
        sig*sqrt(M) for M batches, which understates the error on the sum by
        sqrt(shots per bin per batch). That is a factor of 5-10 at typical batch sizes.

        Pooling within batches deliberately leaves out batch-to-batch drift (sample
        damage, laser or pointing drift), so the result is the statistics-only error.
        Use an empirical noise floor to capture the rest - see
        XSpect_PostProcessing.post_analysis.noise_floor.

        Parameters
        ----------
        runs : list
            The analyzed shot batches to combine.
        data_key, std_key, count_key : str
            Attribute names on each batch for the binned sum, the per-shot spread and
            the shots per bin.
        norm_std_key : str, optional
            Attribute name for the spread of the per-shot area-normalized spectra. If
            present it is pooled the same way and returned as `norm_std`.

        Returns
        -------
        dict
            Keys `summed`, `std` (pooled per-shot spread), `err` (error on `summed`),
            `bincount` (total shots per bin) and, when available, `norm_std`.
        """
        summed = None
        counts = None
        var_num = None          # sum_m (n_mi - 1) * sig^2_mi
        norm_var_num = None
        dof = None              # sum_m (n_mi - 1)

        for run in runs:
            data = getattr(run, data_key, None)
            if data is None:
                continue
            n = np.asarray(getattr(run, count_key)).astype(float)
            std = getattr(run, std_key)

            summed = data.copy() if summed is None else summed + data
            counts = n.copy() if counts is None else counts + n

            # A batch needs two shots in a bin to say anything about the spread.
            # Contribute nothing from the others rather than letting a NaN or a
            # spurious zero propagate into the pool.
            # Batch spreads are population (ddof=0) standard deviations, so the sum of
            # squares of batch m is n_m * sig_m^2 and the unbiased pooled variance is
            # sum_m n_m sig_m^2 / sum_m (n_m - 1). Weighting sig_m^2 by (n_m - 1) instead
            # biased the error low by n_m/(n_m - 1). Bins with fewer than two shots in a
            # batch contribute nothing rather than a NaN or a spurious zero.
            std = np.asarray(std, dtype=float)
            shape = (n.shape[0],) + (1,) * (std.ndim - 1)
            weight = np.where(n > 1, n, 0.0).reshape(shape)
            contrib = np.nan_to_num(std**2, nan=0.0) * weight
            var_num = contrib if var_num is None else var_num + contrib
            dof_m = np.where(n > 1, n - 1, 0.0)
            dof = dof_m.copy() if dof is None else dof + dof_m

            if norm_std_key is not None:
                norm_std = getattr(run, norm_std_key, None)
                if norm_std is not None:
                    norm_contrib = np.nan_to_num(np.asarray(norm_std, dtype=float)**2, nan=0.0) * weight
                    norm_var_num = norm_contrib if norm_var_num is None else norm_var_num + norm_contrib

        if summed is None:
            return None

        shape = (dof.shape[0],) + (1,) * (var_num.ndim - 1)
        safe_dof = np.where(dof > 0, dof, np.nan).reshape(shape)
        pooled_std = np.sqrt(var_num / safe_dof)
        scale = np.sqrt(np.where(counts > 0, counts, np.nan)).reshape(shape)

        result = {'summed': summed,
                  'std': pooled_std,
                  'err': pooled_std * scale,
                  'bincount': counts}
        if norm_var_num is not None:
            result['norm_std'] = np.sqrt(norm_var_num / safe_dof)
        return result

    def combine_runs(self, analysis_object, average_laser_off=False, runs=None, store=True):
        """
        Sum the time-binned laser-on and laser-off spectra over all shot batches and
        form the area-normalized pump-probe difference with its error.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Carries `rois` and, by default, the batches to combine in `analyzed_runs`.
        average_laser_off : bool, optional
            Collapse the laser-off reference to a single time-averaged spectrum and
            reuse it for every delay (default False). Useful when the laser-off shots
            are too sparse per bin to serve as a per-bin reference.
        runs : list, optional
            Batches to combine. Defaults to `analysis_object.analyzed_runs`. Pass a
            subset to combine part of the data, as combine_runs_cumulative does.
        store : bool, optional
            Whether to setattr the results onto `analysis_object` (default True).
            Pass False to get the results back without touching the object.

        Returns
        -------
        dict
            Per-ROI dict of the combined arrays, returned whether or not `store` is set.
        """
        if runs is None:
            runs = analysis_object.analyzed_runs

        roi_list = []
        for i in range(len(analysis_object.rois)):
            roi_list.append('epix_ROI_%i' % (i+1))
        if store:
            setattr(analysis_object, 'roi_list', roi_list)

        combined = {}

        for roi in roi_list:
            label_laser_off = roi + '_xray_not_laser_reduced'
            label_laser_on = roi + '_simultaneous_laser_reduced'

            if getattr(runs[0], label_laser_off + '_time_binned', None) is None:
                continue

            off = self.pool_batch_statistics(runs,
                                             label_laser_off + '_time_binned',
                                             label_laser_off + '_std',
                                             label_laser_off + '_bincount',
                                             label_laser_off + '_norm_std')
            on = self.pool_batch_statistics(runs,
                                            label_laser_on + '_time_binned',
                                            label_laser_on + '_std',
                                            label_laser_on + '_bincount',
                                            label_laser_on + '_norm_std')

            if average_laser_off:
                # One reference spectrum for every delay. The shots from all delay bins
                # are pooled, so the reference error shrinks with the full laser-off
                # shot count rather than the per-bin count.
                n_bins = on['summed'].shape[0]
                total_shots = np.nansum(off['bincount'])
                dof_per_bin = np.where(off['bincount'] > 1, off['bincount'] - 1, 0.0)
                off_dof = np.nansum(dof_per_bin)

                def pool_over_bins(std):
                    """
                    Pool a per-bin laser-off spread over all delay bins into one spectrum.

                    Weights each bin's variance by its degrees of freedom (`bincount - 1`,
                    zero for bins with fewer than two shots; `dof_per_bin` and `off_dof` come
                    from the enclosing scope), sums over the delay axis and divides by the
                    total degrees of freedom. NaN spreads contribute nothing.

                    Parameters
                    ----------
                    std : ndarray or None
                        (bins, pixels) per-shot spread, `off['std']` or `off['norm_std']`.

                    Returns
                    -------
                    ndarray or None
                        (pixels,) pooled per-shot spread, or None if `std` is None or no bin
                        holds two shots; the caller then substitutes an all-NaN spread for
                        `std` and omits `norm_std`.
                    """
                    if std is None or off_dof <= 0:
                        return None
                    var = np.nansum(np.nan_to_num(std**2, nan=0.0) * dof_per_bin[:, np.newaxis], axis = 0)
                    return np.sqrt(var / off_dof)

                off_std = pool_over_bins(off['std'])
                off_norm_std = pool_over_bins(off.get('norm_std'))
                if off_std is None:
                    off_std = np.full(off['summed'].shape[1], np.nan)

                off = {'summed': np.tile(np.nansum(off['summed'], axis = 0), (n_bins, 1)),
                       'std': np.tile(off_std, (n_bins, 1)),
                       'err': np.tile(off_std * np.sqrt(total_shots), (n_bins, 1)),
                       'bincount': np.full(n_bins, total_shots)}
                if off_norm_std is not None:
                    off['norm_std'] = np.tile(off_norm_std, (n_bins, 1))

            results = {roi + '_summed_laser_off': off['summed'],
                       roi + '_summed_laser_on': on['summed'],
                       roi + '_summed_laser_off_std': off['std'],
                       roi + '_summed_laser_on_std': on['std'],
                       roi + '_summed_laser_off_err': off['err'],
                       roi + '_summed_laser_on_err': on['err'],
                       roi + '_summed_laser_off_bincount': off['bincount'],
                       roi + '_summed_laser_on_bincount': on['bincount']}
            for stats, name in ((off, 'off'), (on, 'on')):
                if 'norm_std' in stats:
                    results[roi + '_summed_laser_%s_norm_std' % name] = stats['norm_std']

            # normalize_xes reads the _norm_std/_bincount keys off the object, so stage
            # the results there first even when we are not keeping them.
            target = analysis_object if store else _AttrBag(analysis_object)
            for key, value in results.items():
                setattr(target, key, value)

            self.normalize_xes(target, roi + '_summed_laser_off', pixel_range = [0,None])
            self.normalize_xes(target, roi + '_summed_laser_on', pixel_range = [0,None])

            difference = (getattr(target, roi + '_summed_laser_on_normalized')
                          - getattr(target, roi + '_summed_laser_off_normalized'))
            # Laser-on and laser-off are disjoint shot sets, so they are independent
            # and the errors add in quadrature.
            difference_std = np.sqrt(getattr(target, roi + '_summed_laser_on_normalized_std')**2
                                     + getattr(target, roi + '_summed_laser_off_normalized_std')**2)
            setattr(target, roi + '_summed_difference_normalized', difference)
            setattr(target, roi + '_summed_difference_normalized_std', difference_std)

            for key in ('_summed_laser_off_normalized', '_summed_laser_on_normalized',
                        '_summed_laser_off_normalized_std', '_summed_laser_on_normalized_std',
                        '_summed_difference_normalized', '_summed_difference_normalized_std'):
                results[roi + key] = getattr(target, roi + key)
            combined.update(results)

        return combined

    def combine_runs_cumulative(self, analysis_object, group_by='batch', average_laser_off=False):
        """
        Combine progressively more of the data, to show how the result improves as
        scans are added.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            The completed analysis, with `analyzed_runs` already sorted by
            (run_number, end_index).
        group_by : {'batch', 'run'}, optional
            'batch' adds one shot batch at a time, giving as many points as there are
            batches. 'run' adds a whole run at a time, matching how scans are actually
            accumulated at the beamline.
        average_laser_off : bool, optional
            Passed through to combine_runs.

        Returns
        -------
        list of dict
            One entry per cumulative step, each the combine_runs output plus
            `n_batches`, `runs` (the run numbers included) and `shots` (total shots
            summed over the laser-on bins of the first ROI).
        """
        runs = analysis_object.analyzed_runs
        if group_by == 'batch':
            subsets = [runs[:k] for k in range(1, len(runs) + 1)]
        elif group_by == 'run':
            run_numbers = sorted({r.run_number for r in runs})
            subsets = [[r for r in runs if r.run_number in set(run_numbers[:k])]
                       for k in range(1, len(run_numbers) + 1)]
        else:
            raise ValueError("group_by must be 'batch' or 'run'")

        steps = []
        for subset in subsets:
            result = self.combine_runs(analysis_object, average_laser_off=average_laser_off,
                                       runs=subset, store=False)
            if not result:
                continue
            roi = 'epix_ROI_1'
            on_counts = result.get(roi + '_summed_laser_on_bincount')
            off_counts = result.get(roi + '_summed_laser_off_bincount')
            result['n_batches'] = len(subset)
            result['runs'] = sorted({r.run_number for r in subset})
            shots_on = float(np.nansum(on_counts))
            if average_laser_off:
                # combine_runs tiles the pooled laser-off count into every time bin;
                # those shots exist once
                shots_off = float(np.asarray(off_counts).flat[0]) if np.size(off_counts) else 0.0
            else:
                shots_off = float(np.nansum(off_counts))
            result['shots'] = shots_on + shots_off
            result['shots_laser_on'] = shots_on
            result['shots_laser_off'] = shots_off
            steps.append(result)
        return steps

    _SCANVAR_ARMS = ('simultaneous_laser', 'xray_not_laser')

    def combine_scanvar_batches(self, analysis_object, runs=None, store=True):
        """
        Sum scanvar-binned XES spectra over shot batches, the scan counterpart of
        combine_runs.

        Each batch from ScanAnalysis_1D_XES carries, per ROI and laser arm, the
        spectrum summed over its shots in each scan step (`..._scanvar_reduced_reduced`),
        the per-shot spread of those spectra (`..._reduced_spectrum_std`) and the
        shots per step (`..._bincount`), plus the binned I0 sums. The spectra and I0
        add directly; the spreads pool through pool_batch_statistics, so the error
        on the summed spectrum is the same sqrt(N) * per-shot spread that a single
        whole-run pass gives.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Carries the batches to combine in `analyzed_runs`.
        runs : list, optional
            Batches to combine. Defaults to `analysis_object.analyzed_runs`.
        store : bool, optional
            Whether to setattr the results onto `analysis_object` (default True).

        Returns
        -------
        dict
            The combined arrays, under the same names a single-run
            ScanAnalysis_1D_XES.primary_analysis leaves on its run object:
            `<roi>_<arm>_scanvar_reduced_reduced`, `..._reduced_std` (error on the
            summed spectrum), `..._reduced_spectrum_std` (pooled per-shot spread),
            `..._bincount`, `ipm_<arm>_scanvar_binned`, `ipm_<arm>_bincount`, plus
            `scanvar_bins`, `motorname`, `roi_list`, `scanvar_runs`, `total_shots`
            and any `<roi>_energy`. `run_number` is added when a single run was
            combined.

        Raises
        ------
        ValueError
            If there are no batches, or the batches do not share one scan axis.
            Runs with different axes have to be aligned before summing; see the
            scanvar notebook's combine_scanvar_runs.
        """
        if runs is None:
            runs = analysis_object.analyzed_runs
        runs = list(runs)
        if not runs:
            raise ValueError('No shot batches to combine.')

        reference = np.asarray(runs[0].scanvar_bins, dtype=float)
        for batch in runs[1:]:
            bins = np.asarray(batch.scanvar_bins, dtype=float)
            if bins.shape != reference.shape or not np.allclose(bins, reference, rtol=0, atol=1e-9):
                raise ValueError(
                    'Run %s batch %s-%s has a different scan axis from run %s: %s against '
                    '%s. Combine runs with different scan axes one run at a time and '
                    'align them afterwards.'
                    % (batch.run_number, batch.start_index, batch.end_index,
                       runs[0].run_number, np.array2string(bins, precision=4),
                       np.array2string(reference, precision=4)))

        suffix = '_simultaneous_laser_scanvar_reduced_reduced'
        roi_list = sorted({name[:-len(suffix)] for batch in runs for name in vars(batch)
                           if name.endswith(suffix)},
                          key=lambda s: int(s.split('_')[-1]) if s.split('_')[-1].isdigit() else 0)

        run_numbers = sorted({int(batch.run_number) for batch in runs})
        results = {'scanvar_bins': reference,
                   'motorname': list(getattr(runs[0], 'motorname', []) or []),
                   'roi_list': roi_list,
                   'scanvar_runs': run_numbers,
                   'total_shots': int(sum(getattr(batch, 'run_shots', {}).get('Total', 0)
                                          for batch in runs))}
        if len(run_numbers) == 1:
            results['run_number'] = run_numbers[0]

        for arm in self._SCANVAR_ARMS:
            label = 'ipm_' + arm
            results[label + '_scanvar_binned'] = np.sum(
                [np.asarray(getattr(batch, label + '_scanvar_binned'), dtype=float)
                 for batch in runs], axis = 0)
            results[label + '_bincount'] = np.sum(
                [np.asarray(getattr(batch, label + '_bincount')) for batch in runs], axis = 0)

        for roi in roi_list:
            for arm in self._SCANVAR_ARMS:
                label = '%s_%s_scanvar_reduced' % (roi, arm)
                pooled = self.pool_batch_statistics(runs, label + '_reduced',
                                                    label + '_reduced_spectrum_std',
                                                    label + '_bincount')
                # As in ScanAnalysis_1D_XES.spectrum_error: a step with fewer than two
                # shots in total carries no usable spread.
                err = pooled['err']
                err[pooled['bincount'] < 2] = np.nan
                results[label + '_reduced'] = pooled['summed']
                results[label + '_reduced_std'] = err
                results[label + '_reduced_spectrum_std'] = pooled['std']
                results[label + '_bincount'] = pooled['bincount'].astype(np.int64)
            energy = getattr(runs[0], roi + '_energy', None)
            if energy is not None:
                results[roi + '_energy'] = energy

        if store:
            for key, value in results.items():
                setattr(analysis_object, key, value)
        return results

    def combine_rixs_batches(self, analysis_object, runs=None, store=True):
        """
        Sum RIXS planes over shot batches, the counterpart of combine_runs for the
        RIXSBatchAnalysis controllers.

        Each batch carries, per ROI and laser arm, the emission spectra summed per
        incident-energy bin (`..._reduced_energy_binned`, or per time and energy bin,
        `..._reduced_time_energy_binned`), the shots per bin and the per-shot spread.
        Sums and counts add over batches; the spreads pool element by element as in
        pool_batch_statistics, so the error on the summed plane is the pooled per-shot
        spread times sqrt(shots).

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Carries the batches to combine in `analyzed_runs`.
        runs : list, optional
            Batches to combine. Defaults to `analysis_object.analyzed_runs`.
        store : bool, optional
            Whether to setattr the results onto `analysis_object` (default True).

        Returns
        -------
        dict
            `<roi>_summed_laser_on`, `<roi>_summed_laser_off`, their `_std`, `_err` and
            `_bincount`, plus `energy_bins`, `time_bins` (2D only), `roi_list` and any
            `<roi>_energy`. No area normalization is applied: a RIXS plane is
            normalized per incident energy by the user, not per spectrum.

        Raises
        ------
        ValueError
            If there are no batches or the batches do not share one energy (and time)
            axis.
        """
        if runs is None:
            runs = analysis_object.analyzed_runs
        runs = list(runs)
        if not runs:
            raise ValueError('No shot batches to combine.')

        for axis in ('energy_bins', 'time_bins'):
            reference = getattr(runs[0], axis, None)
            for batch in runs[1:]:
                value = getattr(batch, axis, None)
                if (reference is None) != (value is None) or (
                        reference is not None and not self._config_values_equal(reference, value)):
                    raise ValueError('Run %s batch %s-%s has a different %s from run %s; reprocess the '
                                     'runs with one shared axis (set energy_bins or time_bins).'
                                     % (batch.run_number, batch.start_index, batch.end_index, axis,
                                        runs[0].run_number))

        suffixes = ('_simultaneous_laser_reduced_time_energy_binned', '_simultaneous_laser_reduced_energy_binned')
        roi_list, suffix = [], None
        for candidate in suffixes:
            names = sorted({name[:-len(candidate)] for batch in runs for name in vars(batch) if name.endswith(candidate)},
                           key=lambda s: int(s.split('_')[-1]) if s.split('_')[-1].isdigit() else 0)
            if names:
                roi_list, suffix = names, candidate
                break
        if not roi_list:
            raise ValueError('No RIXS planes (*_reduced_energy_binned or *_reduced_time_energy_binned) on the batches.')
        binned = suffix[len('_simultaneous_laser_reduced'):]   # '_energy_binned' or '_time_energy_binned'

        results = {'roi_list': roi_list, 'energy_bins': np.asarray(runs[0].energy_bins)}
        if getattr(runs[0], 'time_bins', None) is not None:
            results['time_bins'] = np.asarray(runs[0].time_bins)

        for roi in roi_list:
            for arm, name in (('simultaneous_laser', 'on'), ('xray_not_laser', 'off')):
                label = '%s_%s_reduced' % (roi, arm)
                summed = counts = var_num = dof = None
                for batch in runs:
                    data = getattr(batch, label + binned, None)
                    if data is None:
                        continue
                    data = np.asarray(data, dtype=float)
                    n = np.asarray(getattr(batch, label + '_bincount'), dtype=float)
                    std = np.asarray(getattr(batch, label + '_std'), dtype=float)
                    n = np.broadcast_to(n.reshape(n.shape + (1,) * (data.ndim - n.ndim)), data.shape)
                    # unbiased pooling of ddof=0 batch spreads, as in pool_batch_statistics
                    contrib = np.nan_to_num(std**2, nan=0.0) * np.where(n > 1, n, 0.0)
                    weight = np.where(n > 1, n - 1, 0.0)
                    summed = data.copy() if summed is None else summed + data
                    counts = n.copy() if counts is None else counts + n
                    var_num = contrib if var_num is None else var_num + contrib
                    dof = weight.copy() if dof is None else dof + weight
                if summed is None:
                    continue
                pooled_std = np.sqrt(var_num / np.where(dof > 0, dof, np.nan))
                results[roi + '_summed_laser_' + name] = summed
                results[roi + '_summed_laser_%s_bincount' % name] = counts
                results[roi + '_summed_laser_%s_std' % name] = pooled_std
                results[roi + '_summed_laser_%s_err' % name] = pooled_std * np.sqrt(np.where(counts > 0, counts, np.nan))
            energy = getattr(runs[0], roi + '_energy', None)
            if energy is not None:
                results[roi + '_energy'] = energy

        if store:
            for key, value in results.items():
                setattr(analysis_object, key, value)
        return results

    def _check_cache_axes(self, reference_run, reference_batch, run, batch):
        """
        Require that two cached runs share their time, scan and energy axes.

        Combining runs binned onto different axes would add unrelated bins
        together, so this raises rather than interpolating: resampling would
        correlate neighbouring bins and quietly corrupt the noise estimates that
        `XSpect_PostProcessing` depends on.
        """
        axis_keys = ['time_bins', 'scanvar_bins', 'energy_bins']
        axis_keys += sorted(key for key in vars(reference_batch) if key.endswith('_energy'))

        for key in axis_keys:
            reference_value = getattr(reference_batch, key, None)
            value = getattr(batch, key, None)
            if reference_value is None and value is None:
                continue
            if reference_value is None or value is None:
                raise ValueError(
                    'run %s %s the %s axis, but run %s %s. Reprocess both runs with '
                    'the same configuration.'
                    % (reference_run, 'has' if reference_value is not None else 'lacks',
                       key, run, 'has it' if value is not None else 'lacks it'))
            if not self._config_values_equal(reference_value, value):
                raise ValueError(
                    'run %s %s does not match the runs already merged:\n'
                    '  merged (run %s): %s\n'
                    '  run %s: %s'
                    % (run, key, reference_run,
                       self._describe_config_value(np.asarray(reference_value)),
                       run, self._describe_config_value(np.asarray(value))))

    def merge_run_caches(self, analysis_object, runs=None, cache_dir='XSpect_processed',
                         experiment=None, average_laser_off=False,
                         allow_incomplete=False, combine=True, allow_mixed_samples=False):
        """
        Load cached runs into one analysis object and aggregate them.

        The merged object carries the same `analyzed_runs` layout that
        `primary_analysis_parallel_range` produces, so the whole post-processing
        chain - `combine_runs`, `noise_floor`, `snr_window`, `snr_vs_scans` - works
        against it unchanged.

        Parameters
        ----------
        analysis_object : BatchAnalysis
            Receives the merged batches and the combined results. Its current
            configuration is what every cache is validated against.
        runs : list, optional
            Runs to merge. Defaults to every cache file found in `cache_dir`.
        cache_dir : str, optional
            Directory holding the cache files (default 'XSpect_processed').
        experiment : spectroscopy_experiment, optional
            Supplies the experiment id used to build cache filenames.
        average_laser_off : bool, optional
            Passed through to `combine_runs`.
        allow_incomplete : bool, optional
            Permit a run whose batches did not all come back. Off by default,
            because a short run biases the aggregate without changing its shape.
        combine : bool, optional
            Whether to run `combine_runs` after merging (default True).
        allow_mixed_samples : bool, optional
            Permit runs tagged with different samples, or with a sample other than
            `analysis_object.sample`. Off by default. Untagged runs are allowed with
            a warning.

        Returns
        -------
        BatchAnalysis
            The same `analysis_object`, for convenience.

        Raises
        ------
        FileNotFoundError
            If a requested run has no cache, or `cache_dir` holds none at all.
        ValueError
            If a cached configuration differs from the current one, if a cache is
            incomplete, or if the runs disagree on their time or energy axes.
        """
        if runs is None:
            paths = sorted(glob.glob(os.path.join(cache_dir, '*_Run[0-9][0-9][0-9][0-9]*.pkl')))
            if not paths:
                raise FileNotFoundError('No run caches found in %s' % cache_dir)
        else:
            paths = []
            for run in runs:
                path = self.cache_path(analysis_object, run, cache_dir=cache_dir,
                                       experiment=experiment)
                if not os.path.exists(path):
                    raise FileNotFoundError('No cache for run %s at %s. Process it first.'
                                            % (run, path))
                paths.append(path)

        current_config = self.cache_config(analysis_object)
        batches = []
        merged_runs = []
        merged_samples = {}
        reference = None

        for path in paths:
            payload = self.load_run_cache(path)
            run = payload['run']

            if (reference is None and getattr(analysis_object, 'increment', None) is None
                    and payload.get('config', {}).get('increment') is not None):
                # fresh kernel: take the batch size from the first cache, then hold every
                # other run to it
                analysis_object.increment = payload['config']['increment']
                current_config = self.cache_config(analysis_object)
                self._cache_status(analysis_object, 'Adopted increment %s from the cache of run %s'
                                   % (analysis_object.increment, run))

            if not payload.get('complete', False) and not allow_incomplete:
                raise ValueError(
                    'Cache for run %s is incomplete (%s of %s batches) and would bias '
                    'the merge without changing its shape. Reprocess the run, or pass '
                    'allow_incomplete=True to accept it.'
                    % (run, payload.get('n_batches'), payload.get('n_batches_expected')))

            differences = self.compare_cache_config(payload.get('config', {}),
                                                    current_config)
            if differences:
                raise ValueError(
                    'Cached config for run %s does not match the current analysis:\n'
                    '  %s\n'
                    'Delete %s and reprocess the run, or restore the configuration.'
                    % (run, '\n  '.join(differences), path))

            payload_batches = [_CachedBatch(attributes) for attributes in payload['batches']]
            if not payload_batches:
                raise ValueError('Cache for run %s at %s holds no batches.' % (run, path))

            if reference is None:
                reference = (run, payload_batches[0], payload.get('experiment', {}))
            else:
                # Run numbers repeat across experiments, and a bare glob of
                # cache_dir would happily pick up another experiment's files.
                cached_id = payload.get('experiment', {}).get('experiment_id')
                reference_id = reference[2].get('experiment_id')
                if cached_id != reference_id:
                    raise ValueError(
                        'Cache for run %s belongs to experiment %r but the runs '
                        'already merged belong to %r. Run numbers are not unique '
                        'across experiments; use a separate cache_dir per experiment.'
                        % (run, cached_id, reference_id))
                self._check_cache_axes(reference[0], reference[1], run, payload_batches[0])

            batches.extend(payload_batches)
            merged_runs.append(run)
            merged_samples[run] = self._normalize_sample(payload.get('sample'))

        # Before anything is set on the object, so a refusal leaves it as it was.
        warning = self.check_samples(merged_samples, allow_mixed_samples=allow_mixed_samples,
                                      expected=getattr(analysis_object, 'sample', None),
                                      context='runs %s' % merged_runs)
        if warning:
            self._cache_status(analysis_object, warning)
            warnings.warn(warning)

        # Same ordering primary_analysis_parallel_range leaves behind, so anything
        # downstream that assumes shot order sees what it expects.
        batches.sort(key=lambda batch: (getattr(batch, 'run_number', 0),
                                        getattr(batch, 'end_index', 0)))
        analysis_object.analyzed_runs = batches

        # combine_runs derives roi_list from len(analysis_object.rois), and the
        # post-processing reads time_bins off the object, so restore both from the
        # cache in case the merge is happening in a freshly built object.
        for key in ('rois', 'time_bins'):
            if current_config.get(key) is not None:
                setattr(analysis_object, key, current_config[key])
        analysis_object.cache_merged_runs = merged_runs
        analysis_object.cache_merged_samples = merged_samples

        self._cache_status(analysis_object,
                           'Merged %d cached run(s) %s from %s: %d shot batches'
                           % (len(merged_runs), merged_runs, cache_dir, len(batches)))

        if combine:
            # A controller that aggregates differently (ScanAnalysis_1D_XES bins by
            # scan step, not time) supplies its own combine step.
            combiner = getattr(analysis_object, 'combine_analyzed_runs', None)
            if combiner is not None:
                combiner(self, average_laser_off=average_laser_off)
            else:
                self.combine_runs(analysis_object, average_laser_off=average_laser_off)

        return analysis_object

class XASAnalysis(SpectroscopyAnalysis):
    """
    X-ray absorption spectroscopy (XAS) steps on top of `SpectroscopyAnalysis`.

    Works on per-shot scalar signals (a fluorescence or transmission detector
    already reduced to one number per shot) rather than image stacks. Adds
    incident-energy binning (`energy_binning`, which sets `energy_bins` and
    `energy_bin_indices` on the run), construction and pruning of the energy
    grid (`make_energy_axis`, `trim_energy`), and reductions by energy
    (`reduce_detector_energy`), by time (`reduce_detector_temporal`, a 1D
    override of the base-class method) and by both
    (`reduce_detector_energy_temporal`). The XAS controllers create one per
    shot batch; the RIXS controllers borrow `energy_binning` from it.

    The class has no attributes of its own.
    """
    def __init__(self):
        """
        Create an XAS analysis helper; no attributes are set.

        All state lives on the `spectroscopy_run` passed to each method.
        """
        pass;
    def trim_energy(self,run,threshold=120):
        """
        Trim energy values to remove bins with fewer shots than a specified threshold.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        threshold : int, optional
            The minimum number of shots required to keep a energy value (default is 120).
        """
        energy_bins = np.sort(getattr(run, 'energy_bins'))
        energies = np.sort(getattr(run, 'energy'))

        counts, bin_edges = np.histogram(energies, bins=energy_bins)
        valid_bins = counts >= threshold

        trimmed_bin_edges = bin_edges[:-1][valid_bins]

        setattr(run,  'energy_bins', np.sort(trimmed_bin_edges))
        self.make_energy_axis(run, trimmed_bin_edges)
        
    def make_energy_axis(self,run,energies):
        """
        Generate energy bins and centers from given energy values.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        energies : array-like
            Array of energy values to be used for creating energy bins.
        """
        elist=energies
        addon = (elist[-1] - elist[-2])/2
        elist2 = np.append(elist,elist[-1]+addon)
        elist_center = np.empty_like(elist)

        for ii in np.arange(elist_center.shape[0]):
            if ii == elist_center.shape[0]:
                elist_center[ii] = elist[-1]+addon
            else:
                elist_center[ii] = elist2[ii+1] - (elist2[ii+1] - elist2[ii])/2    
    
        setattr(run,'energy_bins',elist_center)
        setattr(run,'energies',elist)
        
    def reduce_detector_energy_temporal(self, run, detector_key, timing_bin_key_indices,energy_bin_key_indices,average=True):
        """
        Reduce detector data temporally and by energy bins.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        timing_bin_key_indices : str
            The key corresponding to the timing bin indices.
        energy_bin_key_indices : str
            The key corresponding to the energy bin indices.
        average : bool, optional
            Whether to average the reduced data (default is True).
        """
        detector = getattr(run, detector_key)
        timing_indices = getattr(run, timing_bin_key_indices)#digitized indices from detector
        energy_indices = getattr(run, energy_bin_key_indices)#digitized indices from detector
        reduced_array = np.zeros((np.shape(run.time_bins)[0], np.shape(run.energy_bins)[0]))
        reduced_std = np.zeros_like(reduced_array)

        # drop shots outside either axis rather than wrapping index -1 into the last bin
        in_range = ((timing_indices >= 0) & (timing_indices < reduced_array.shape[0])
                    & (energy_indices >= 0) & (energy_indices < reduced_array.shape[1]))
        timing_indices = timing_indices[in_range]
        energy_indices = energy_indices[in_range]
        detector = detector[in_range]
        
        unique_indices = np.column_stack((timing_indices, energy_indices))

        counts = np.zeros_like(reduced_array)
        for ii in np.arange(reduced_array.shape[0]):
            for jj in np.arange(reduced_array.shape[1]):
                mask = (timing_indices == ii) & (energy_indices == jj)
                n = int(np.sum(mask))
                # a single shot carries no measurable spread, as in reduce_detector_1D
                reduced_std[ii,jj] = np.nanstd(detector[mask], axis = 0) if n > 1 else np.nan
                counts[ii,jj] = n

        np.add.at(reduced_array, (unique_indices[:, 0], unique_indices[:, 1]), detector)

        
        setattr(run, detector_key+'_time_energy_binned', reduced_array)
        setattr(run, detector_key+'_bincount', counts)
        setattr(run, detector_key+'_std',reduced_std)
        
        run.update_status('Detector %s binned in time into key: %s'%(detector_key,detector_key+'_time_energy_binned') )

        
    def reduce_detector_energy(self, run, detector_key, energy_bin_key_indices, average = False, not_energy=False):
        """
        Reduce detector data by energy bins.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        energy_bin_key_indices : str
            The key corresponding to the energy bin indices.
        average : bool, optional
            Whether to average the reduced data (default is False).
        not_energy : bool, optional
            Whether to indicate that energy is not being used (default is False).

        """
        detector = getattr(run, detector_key)
        
        indices = getattr(run, energy_bin_key_indices)#digitized indices from detector
        if not_energy:
            reduced_array = np.zeros(np.max(indices)+1 )
        else:
            reduced_array = np.zeros(np.shape(run.energy_bins)[0]) 
        reduced_std = np.zeros_like(reduced_array)
        counts = np.zeros_like(reduced_array)
        
        # np.add.at(reduced_array, energy_indices, detector)
        if average:
            np.add.at(reduced_array, indices, detector)
            reduced_array /= counts[:, None]
        else:
            np.add.at(reduced_array, indices, detector)
            
        # counts = np.bincount(indices)
    
        for i in np.arange(reduced_std.shape[0]):
            mask = (indices == i)
            reduced_std[i] = np.nanstd(detector[mask][:], axis = 0)
            counts[i] = np.nansum(mask)

            
        setattr(run, detector_key+'_energy_binned', reduced_array)
        setattr(run, detector_key+'_bincount', counts)
        setattr(run, detector_key+'_std',reduced_std)
        
        run.update_status('Detector %s binned in energy into key: %s'%(detector_key,detector_key+'_energy_binned') )
        
    def reduce_detector_temporal(self, run, detector_key, timing_bin_key_indices, average=False):
        """
        Reduce detector data temporally. Specifically the 1d detector output for XAS data.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        detector_key : str
            The key corresponding to the detector data.
        timing_bin_key_indices : str
            The key corresponding to the timing bin indices.
        average : bool, optional
            Whether to average the reduced data (default is False).
        """
        detector = getattr(run, detector_key)
        time_bins=run.time_bins
        indices = getattr(run, timing_bin_key_indices)#digitized indices from detector
        expected_length = np.shape(time_bins)[0]
        # drop shots outside the time axis; the detector used to be added twice here,
        # and average=True divided by an all-zero count array
        in_range = (indices >= 0) & (indices < expected_length)
        indices = indices[in_range]
        detector = detector[in_range]
        reduced_array = np.zeros(expected_length)
        np.add.at(reduced_array, indices, detector)
        counts = np.bincount(indices, minlength=expected_length)[:expected_length].astype(float)
        if average:
            reduced_array = reduced_array / np.where(counts > 0, counts, np.nan)

        reduced_std = np.full(expected_length, np.nan)
        for i in np.arange(expected_length):
            if counts[i] > 1:
                reduced_std[i] = np.nanstd(detector[indices == i], axis = 0)

        setattr(run, detector_key+'_time_binned', reduced_array)
        setattr(run, detector_key+'_bincount', counts)
        setattr(run, detector_key+'_std',reduced_std)
        run.update_status('Detector %s binned in time into key: %s'%(detector_key,detector_key+'_time_binned') )
        
    def energy_binning(self,run,energy_bins,energy_key='energy'):
        """
        Generate energy bin indices from energy data and bins.

        Parameters
        ----------
        run : object
            The spectroscopy run instance.
        energy_bins_key : str
            The key corresponding to the energy bins.
        energy_key : str, optional
            The key corresponding to the energy data (default is 'energy').
        """
        # energy=getattr(run,energy_key)
        # bins=getattr(run,energy_bins_key)
        # run.energy_bin_indices=np.digitize(energy, bins)
        run.energy_bins = energy_bins
        energy = getattr(run, energy_key)
        energy_bins_centered, run.energy_bin_indices = self.center_binning(energy, run.energy_bins)
        run.energy_bin_indices = run.energy_bin_indices - 1
        
        # run.update_status('Generated energy bins from %f to %f in %d steps.' % (np.min(bins),np.max(bins),len(bins)))
        run.update_status('Generated energy bins.')

class vonHamos:
    """
    d-spacings, Bragg angles and the energy axis of a von Hamos spectrometer.

    Stateless: every method is a pure function of its arguments. Lattice
    constants and d-spacings are in Angstrom, Bragg angles in degrees,
    energies in eV (through hc = 12398.419 eV*Angstrom) and distances in mm.
    Only Si, Ge and LiNbO3 have tabulated lattice constants.
    `BatchAnalysis._crystal_geometry` uses `dspacing` to turn a `crystal_dict`
    entry ({'crystal', 'h', 'k', 'l', 'radius', 'detector_distance'}) into the
    d-spacing fed to `XESAnalysis.make_energy_axis`, and
    `SpectrumDerivativeAnalyzer` inherits the rest for its calibration.
    """
    def __init__(self):
        """Create a geometry helper; no attributes are set."""
        pass

    def dspacing_cubic(self, a, h, k, l):
        """
        d-spacing of the (h k l) planes of a cubic lattice.

        Evaluates d = a / sqrt(h^2 + k^2 + l^2).

        Parameters
        ----------
        a : float
            Lattice constant, in Angstrom.
        h, k, l : int
            Miller indices.

        Returns
        -------
        float
            Interplanar spacing in the units of `a`.
        """
        d = a/(np.sqrt(h**2 + k**2 + l**2))
        return d

    def dspacing_hexagonal(self, a, c, h, k, l):
        """
        d-spacing of the (h k l) planes of a hexagonal lattice.

        Evaluates 1/d^2 = (4/3) (h^2 + hk + k^2) / a^2 + l^2 / c^2.

        Parameters
        ----------
        a, c : float
            Lattice constants, in Angstrom.
        h, k, l : int
            Miller indices.

        Returns
        -------
        float
            Interplanar spacing in the units of `a` and `c`.
        """
        d = np.sqrt(1/((4/3)*((h**2 + h*k + k**2)/(a**2)) + (l**2)/(c**2)))
        return d
               
    def dspacing(self, crystal, h, k, l):
        """
        d-spacing of the (h k l) reflection of a named analyzer crystal.

        Uses built-in lattice constants: Si a = 5.430986 A and Ge a = 5.65774 A
        through `dspacing_cubic`; LiNbO3 a = 5.148 A, c = 13.863 A through
        `dspacing_hexagonal`. Any other name raises `UnboundLocalError`, since
        `d` is never assigned.

        Parameters
        ----------
        crystal : {'Si', 'Ge', 'LiNbO3'}
            Crystal name.
        h, k, l : int
            Miller indices of the reflection.

        Returns
        -------
        float
            d-spacing in Angstrom.
        """
        if crystal == 'Si':
            a = 5.430986 # Angstrom
            d = self.dspacing_cubic(a, h, k, l)
        elif crystal == 'Ge':
            a = 5.65774 # Angstrom
            d = self.dspacing_cubic(a, h, k, l)
        elif crystal == 'LiNbO3':
            a = 5.148 # Angstrom
            c = 13.863 # Angstrom
            d = self.dspacing_hexagonal(a, c, h, k, l)
        return d

    def bragg2eV(self, bragg_angle, dspacing):
        """
        Photon energy diffracted at a Bragg angle: E = hc / (2 d sin(theta)).

        Parameters
        ----------
        bragg_angle : float or array
            Bragg angle theta in degrees.
        dspacing : float
            Crystal d-spacing in Angstrom.

        Returns
        -------
        float or array
            Energy in eV, with hc = 12398.419 eV*Angstrom.
        """
        conversion_factor = 12398.419 # eV - Angstrom
        energy = conversion_factor/(2*dspacing*np.sin(np.deg2rad(bragg_angle))) # eV
        return energy

    def eV2bragg(self, energy, dspacing):
        """
        Bragg angle that diffracts a photon energy: theta = arcsin(hc / (2 d E)).

        Parameters
        ----------
        energy : float or array
            Photon energy in eV.
        dspacing : float
            Crystal d-spacing in Angstrom.

        Returns
        -------
        float or array
            Bragg angle in degrees, with hc = 12398.419 eV*Angstrom. NaN where
            hc / (2 d E) exceeds 1, i.e. the energy is below the backscattering
            limit of the reflection.
        """
        conversion_factor = 12398.419 # eV - Angstrom
        bragg_angle = np.rad2deg(np.arcsin(conversion_factor/(energy*2*dspacing)))
        return bragg_angle

    def vH_energy_axis(self, avg_detector_distance, spectrum_length, crystal, h, k, l, crystal_radius, pixel_width = 0.05):
        """
        Energy of each detector pixel for a von Hamos geometry.

        Pixel i sits at `d_rel = i*pixel_width - (spectrum_length-1)*pixel_width/2`,
        in mm from the detector center. Its Bragg angle is
        `arctan(2*crystal_radius / (d_rel + avg_detector_distance))` and its energy
        hc / (2 d sin(theta)) with the d-spacing from `dspacing`.
        `SpectrumDerivativeAnalyzer.correct_energy_to_ref` calls this with twice
        its corrected distance. (`XESAnalysis.make_energy_axis`, which the
        controllers use, is a separate implementation of the same geometry that
        takes the d-spacing directly.)

        Parameters
        ----------
        avg_detector_distance : float
            Distance added to every pixel's `d_rel` before the arctan, in mm.
        spectrum_length : int
            Number of pixels along the dispersive axis.
        crystal : {'Si', 'Ge', 'LiNbO3'}
            Analyzer crystal, passed to `dspacing`.
        h, k, l : int
            Miller indices of the reflection.
        crystal_radius : float
            Crystal bending radius in mm; the formula uses `2*crystal_radius`.
        pixel_width : float, optional
            Pixel pitch in mm (default 0.05, the ePix pitch).

        Returns
        -------
        ndarray
            Energy in eV per pixel, shape (spectrum_length,).
        """
        conversion_factor = 12398.419 # eV - Angstrom
        n_pix = np.arange(spectrum_length) # pixel index
        d_rel = n_pix*pixel_width - (np.max(n_pix*pixel_width) - np.min(n_pix*pixel_width))/2 # relative distance from center of detector
        dspacing = self.dspacing(crystal, h, k, l)
        energy = conversion_factor/(2*dspacing*np.sin(np.arctan((2*crystal_radius)/(d_rel + avg_detector_distance))))
        return energy

class SpectrumDerivativeAnalyzer(vonHamos):
    """
    Interactive derivative zero-crossing finder for von Hamos energy calibration.

    Given a crystal description and a 1D emission spectrum (one value per
    pixel), builds the pixel energy axis from the geometry, plots the
    spectrum and lets the user drag-select a region. For the selection it
    Savitzky-Golay smooths the data, takes the numerical derivative with
    respect to energy and linearly interpolates the first sign change of that
    derivative, i.e. an extremum of the smoothed spectrum. When a reference
    energy is given, `correct_energy_to_ref` then solves for the detector
    distance that moves the extremum onto the reference and rebuilds the
    energy axis with it. XSpect_FeFoil.ipynb uses it with Fe foil K-alpha1
    and K-beta1,3 lines to calibrate `crystal_dict['detector_distance']` for
    each ROI. Call `show()` to display the results widget and the figure.

    The energy axis is hc / (2 d sin(arctan(2 R / (d_rel + 2 D)))) with
    hc = 12398 eV*Angstrom, D = `xtal_dict['detector_distance']` and R the
    bending radius, both in mm. `ref_energy` is needed in practice: `on_select`
    calls `correct_energy_to_ref(self.ref_energy)` whenever a zero crossing is
    found, which fails on None, and `display_info` prints the corrected
    distance.

    Parameters
    ----------
    xtal_dict : dict
        Keys 'crystal' ('Si', 'Ge' or 'LiNbO3'), 'h', 'k', 'l', 'radius' (mm)
        and 'detector_distance' (mm), the same entry `BatchAnalysis.crystal_dict`
        takes.
    y_data : ndarray
        Spectrum intensity per pixel. Must be a NumPy array, since
        `y_data.shape[0]` sets the number of pixels before any conversion.
    smooth_window : int, optional
        Savitzky-Golay window length (default 11). Selections with fewer
        points than this are differentiated without smoothing.
    poly_order : int, optional
        Savitzky-Golay polynomial order (default 3).
    ref_energy : float, optional
        Known line energy in eV to calibrate against.

    Attributes
    ----------
    crystal, h, k, l
        Crystal name and reflection from `xtal_dict`.
    d_space : float
        d-spacing in Angstrom from `dspacing`.
    crystal_radius : float
        Bending radius in mm.
    d_rel : ndarray
        Pixel positions in mm relative to the detector center (0.05 mm pitch).
    x_data, y_data : ndarray
        Energy axis in eV from the uncorrected geometry, and the spectrum.
    smooth_window, poly_order, ref_energy
        As passed in.
    x_min, x_max : float or None
        Selected energy region.
    x_selected, y_selected, derivative : ndarray
        Data inside the selection and its (smoothed) derivative.
    zero_crossing, zero_crossing_y : float or None
        Energy of the first derivative sign change and the cubic-interpolated
        intensity there.
    zero_crossing_indx, corrected_distance, corrected_energy_axis
        Set by `correct_energy_to_ref`: nearest pixel to the zero crossing,
        the detector distance in mm (same convention as
        `xtal_dict['detector_distance']`) and the energy axis rebuilt with it.
    fig, ax1, ax2, span, info_output
        Matplotlib figure, spectrum and derivative axes, the `SpanSelector`
        and the ipywidgets `Output` holding the results text.
    """
    def __init__(self, xtal_dict, y_data, smooth_window=11, poly_order=3, ref_energy = None):
        """
        Interactive spectrum analyzer for finding derivative zero crossings.
        
        Parameters:
        -----------
        x_data : array-like
            X-values of the spectrum
        y_data : array-like
            Y-values of the spectrum
        smooth_window : int
            Window length for Savitzky-Golay smoothing (must be odd)
        poly_order : int
            Polynomial order for Savitzky-Golay smoothing
        """

        self.crystal = xtal_dict['crystal']
        self.h = xtal_dict['h']
        self.k = xtal_dict['k']
        self.l = xtal_dict['l']
        self.d_space = self.dspacing(self.crystal, self.h, self.k, self.l)
        
        self.crystal_radius = xtal_dict['radius']
        detector_distance = xtal_dict['detector_distance']*2

        # conversion_factor = 12398.419 # eV - Angstrom
        conversion_factor = 12398 # eV - Angstrom
        n_pix = np.arange(y_data.shape[0]) # pixel index
        pixel_width = 0.05
        self.d_rel = n_pix*pixel_width - (np.max(n_pix*pixel_width) - np.min(n_pix*pixel_width))/2 # relative distance from center of detector
        x_data = conversion_factor/(2*self.d_space*np.sin(np.arctan((2*self.crystal_radius)/(self.d_rel + detector_distance))))

        if ref_energy is not None:
            self.ref_energy = ref_energy
        else:
            self.ref_energy = None
        
        self.x_data = np.array(x_data)
        self.y_data = np.array(y_data)
        self.smooth_window = smooth_window
        self.poly_order = poly_order
        
        # Store selected region
        self.x_min = None
        self.x_max = None
        
        self.zero_crossing = None
        
        # Setup the figure
        self.setup_plot()
        
    def setup_plot(self):
        """Initialize the interactive plot"""
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.fig.suptitle('Interactive Spectrum Derivative Analyzer', fontsize=14)
        
        # Plot original spectrum
        self.line_spectrum, = self.ax1.plot(self.x_data, self.y_data, 'k-', label='Spectrum')
        if self.ref_energy is not None:
            self.ax1.axvline(self.ref_energy, color = 'r', linestyle = '--', label = 'Ref Energy: %.2f' % (self.ref_energy))
        self.ax1.set_xlim([np.nanmin(self.x_data), np.nanmax(self.x_data)])
        self.ax1.set_xlabel('X')
        self.ax1.set_ylabel('Y')
        self.ax1.set_title('Original Spectrum (Click and Drag to Select Region)')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.legend()
        
        # Setup derivative plot
        self.ax2.set_xlim([np.nanmin(self.x_data), np.nanmax(self.x_data)])
        self.ax2.set_xlabel('X')
        self.ax2.set_ylabel('dY/dX')
        self.ax2.set_title('Derivative (Zero Crossings)')
        self.ax2.grid(True, alpha=0.3)
        
        # Add span selector for region selection
        self.span = SpanSelector(
            self.ax1,
            self.on_select,
            'horizontal',
            useblit=True,
            props=dict(alpha=0.3, facecolor='red'),
            interactive=True,
            drag_from_anywhere=True
        )
        
        # Initialize plot elements
        self.line_derivative = None
        self.line_zero = None
        self.scatter_zero = None
        self.vline_spectrum = None
        
        # Info text widget
        self.info_output = widgets.Output()
        
        plt.tight_layout()
        
    def on_select(self, xmin, xmax):
        """Callback for region selection"""
        self.x_min = xmin
        self.x_max = xmax
        
        # Calculate derivative and find zero crossing
        self.calculate_derivative()
        self.find_zero_crossing()
        self.update_plot()
        if self.zero_crossing is not None:
            self.correct_energy_to_ref(self.ref_energy)
        self.display_info()
        
    def calculate_derivative(self):
        """Calculate derivative in selected region"""
        # Get indices for selected region
        mask = (self.x_data >= self.x_min) & (self.x_data <= self.x_max)
        self.x_selected = self.x_data[mask]
        self.y_selected = self.y_data[mask]
        
        if len(self.x_selected) < self.smooth_window:
            self.derivative = np.gradient(self.y_selected, self.x_selected)
        else:
            # Smooth the data using Savitzky-Golay filter
            y_smooth = savgol_filter(self.y_selected, 
                                    min(self.smooth_window, len(self.y_selected) - 1 if len(self.y_selected) % 2 == 0 else len(self.y_selected)),
                                    self.poly_order)
            # Calculate derivative
            self.derivative = np.gradient(y_smooth, self.x_selected)
    
    def find_zero_crossing(self):
        """Find zero crossing point in derivative"""
        self.zero_crossing = None
        self.zero_crossing_y = None
        
        # Find sign changes
        sign_changes = np.where(np.diff(np.sign(self.derivative)))[0]
        
        if len(sign_changes) > 0:
            # Use the first zero crossing (you can modify this logic)
            idx = sign_changes[0]
            
            # Linear interpolation for more accurate zero crossing
            x1, x2 = self.x_selected[idx], self.x_selected[idx + 1]
            y1, y2 = self.derivative[idx], self.derivative[idx + 1]
            
            # Find x where derivative crosses zero
            self.zero_crossing = x1 - y1 * (x2 - x1) / (y2 - y1)
            
            # Get corresponding y-value from original spectrum
            interp_func = interp1d(self.x_selected, self.y_selected, kind='cubic')
            self.zero_crossing_y = interp_func(self.zero_crossing)
    
    def update_plot(self):
        """Update the plots with derivative and zero crossing"""
        # Clear previous derivative plot
        self.ax2.clear()
        self.ax2.set_xlabel('X')
        self.ax2.set_ylabel('dY/dX')
        self.ax2.set_title('Derivative (Zero Crossings)')
        self.ax2.grid(True, alpha=0.3)
        
        # Plot derivative
        self.ax2.plot(self.x_selected, self.derivative, 'k-', label='Derivative')
        self.ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        
        # Plot zero crossing on derivative
        if self.zero_crossing is not None:
            deriv_interp = interp1d(self.x_selected, self.derivative, kind='linear')
            self.ax2.scatter([self.zero_crossing], [0], 
                           color='red', s=100, zorder=5, 
                           label=f'Zero Crossing: x={self.zero_crossing:.4f}')
            
            # Add vertical line on spectrum plot
            if self.vline_spectrum is not None:
                self.vline_spectrum.remove()
            self.vline_spectrum = self.ax1.axvline(x=self.zero_crossing, 
                                                   color='red', 
                                                   linestyle='--', 
                                                   linewidth=2,
                                                   label=f'Zero at x={self.zero_crossing:.4f}')
            
            # Add point on spectrum
            self.ax1.scatter([self.zero_crossing], [self.zero_crossing_y], 
                           color='red', s=100, zorder=5)
        
        self.ax2.legend()
        self.ax1.legend()
        self.fig.canvas.draw_idle()
    
    def display_info(self):
        """Display information about the analysis"""
        with self.info_output:
            self.info_output.clear_output(wait=True)
            print("="*50)
            print("ANALYSIS RESULTS")
            print("="*50)
            print(f"Selected Region: [{self.x_min:.4f}, {self.x_max:.4f}]")
            print(f"Number of points: {len(self.x_selected)}")
            
            if self.zero_crossing is not None:
                print(f"\n🎯 Zero Crossing Found!")
                print(f"   X-value: {self.zero_crossing:.6f}")
                print(f"   Y-value: {self.zero_crossing_y:.6f}")
                print(f"   Corrected detector distance: {self.corrected_distance:.6f}")
            else:
                print("\n❌ No zero crossing found in selected region")
            print("="*50)

    def correct_energy_to_ref(self, reference_energy):
        """
        Find the detector distance that moves the zero crossing to a reference energy.

        Takes the pixel of `x_data` nearest `zero_crossing` (stored as
        `zero_crossing_indx`), computes the Bragg angle of `reference_energy`
        from `d_space`, and inverts the geometry used in `__init__`,
        tan(theta) = 2 R / (d_rel + 2 D), for the distance D:

            D = R / tan(theta_ref) - d_rel[pixel] / 2

        D is in mm, in the same convention as `xtal_dict['detector_distance']`,
        so it can replace that entry in `BatchAnalysis.crystal_dict`. The energy
        axis is then rebuilt as `vH_energy_axis(2*D, ...)` at the 0.05 mm pixel
        pitch. Both results are also stored as `corrected_distance` and
        `corrected_energy_axis`. `on_select` calls this after every selection
        that yields a zero crossing.

        Parameters
        ----------
        reference_energy : float
            Known energy of the selected feature, in eV. Must not be None.

        Returns
        -------
        tuple of (float, ndarray)
            Corrected detector distance in mm and the corrected energy axis in
            eV, one value per pixel of `y_data`.

        Notes
        -----
        This method uses hc = 12398 eV*Angstrom while `vH_energy_axis` uses
        12398.419, so on the returned axis the zero-crossing pixel reads
        `reference_energy * 12398.419/12398`, about 0.2 eV above the reference
        at Fe K-alpha, in addition to the rounding to the nearest pixel.
        """
        self.zero_crossing_indx = np.argmin(np.abs(self.x_data - self.zero_crossing))
        # conversion_factor = 12398.419 # eV - Angstrom
        conversion_factor = 12398 # eV - Angstrom
        self.corrected_distance = self.crystal_radius/np.tan(np.arcsin(conversion_factor/(reference_energy*2*self.d_space))) - self.d_rel[self.zero_crossing_indx]/2
        self.corrected_energy_axis = self.vH_energy_axis(self.corrected_distance*2, self.y_data.shape[0], self.crystal, self.h, self.k, self.l, self.crystal_radius, pixel_width = 0.05)

        return self.corrected_distance, self.corrected_energy_axis
    
    def show(self):
        """Display the interactive widget"""
        display(self.info_output)
        plt.show()
