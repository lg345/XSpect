import h5py
#import psana
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit, minimize
from multiprocessing import Pool, TimeoutError
import os
from functools import partial
import time
import sys
from datetime import datetime
import argparse
from XSpect.XSpect_Analysis import *
from XSpect.XSpect_Analysis import spectroscopy_run
from multiprocessing import Pool
from tqdm import tqdm
import warnings
import psutil
from collections import defaultdict, Counter
import pickle


class BatchAnalysis:
    """
    Base controller that drives a primary analysis over a list of runs.

    Holds the analysis configuration (keys to load, ROIs, ADU cutoff, time and
    crystal settings), the run numbers to process, a timestamped status log and
    the per-run or per-shot-batch results in `analyzed_runs`. Subclasses
    implement `primary_analysis(experiment, run, ...)`, which builds a
    `spectroscopy_run`, reduces it and returns it. Runs can be processed one at
    a time (`primary_analysis_loop`), one run per worker
    (`primary_analysis_parallel_loop`) or in shot batches of `increment` shots
    (`primary_analysis_parallel_range`), optionally with a per-run result cache
    (`primary_analysis_cached`).

    Hooks for subclasses: `_prepare_runs` derives anything every shot batch of
    a run must share before the workers are forked, and `combine_analyzed_runs`
    chooses how the batches are aggregated (by default
    `XESAnalysis.combine_runs`, which sums the time-binned XES spectra of all
    batches and forms the normalized laser-on minus laser-off difference).
    """
    def __init__(self, verbose=False):
        """
        Set the default analysis configuration and empty result containers.

        Parameters
        ----------
        verbose : bool, optional
            Stored as `self.verbose`; when True every `update_status` message is
            printed as it is logged (default False).

        Notes
        -----
        Attributes set here, grouped by purpose.

        Bookkeeping: `verbose`, `status` and `status_datetime` (the latter two are
        parallel lists filled by `update_status`), `runs` (run numbers to
        process), `run_shots` (run number to total shots, filled by
        `parse_run_shots`), `run_shot_ranges` (filled by `break_into_shot_ranges`),
        `analyzed_runs` (results) and `filters` (shot filters added with
        `add_filter`).

        HDF5 keys: `keys` and `friendly_names` (per-shot keys loaded with
        `load_run_keys`, set through `set_key_aliases`), `key_epix` and
        `friendly_name_epix` (the detector image stack, loaded separately; defaults
        ['epix_2/ROI_0_area'] and ['epix']), `lxt_key` ('lxt_ttc'), `import_roi`
        (column ROIs applied while loading, None) and `keys_to_save` (run-object
        attributes kept when a run is purged with `purge_all_keys`: 'start_index',
        'end_index', 'run_file', 'run_number', 'verbose', 'status',
        'status_datetime', 'epix_ROI_1_summed', 'epix_summed', 'run_shots' and
        'total_shots'; several primary analyses extend this list in place).

        Detector reduction: `rois` ([[0, None]], column ranges), `combine_rois`
        (True), `adu_cutoff` (3.0 ADU; a [low, high] list is also accepted),
        `angle` (0.0 degrees, or one angle per ROI), `transpose` (False),
        `patch_mode` ('average'), `start_index` (0) and `end_index` (None, whole
        run), `use_droplets` (False), `arbitrary_filter` (False), `hitfind` (False)
        and `scattering` (False normalizes on the ipm key, True on the summed
        epix10k2M azimuthal average).

        Time axis: `mintime`, `maxtime`, `numpoints`, `time_step` and `time_bins`,
        all None; `_resolve_time_bins` builds `time_bins` (picoseconds) from the
        others when it is not given directly.

        Von Hamos geometry defaults for the XES energy axis: `xes_line` ('kbeta'),
        `crystal_detector_distance` (50.6 mm), `crystal_d_space` (0.895 Angstrom)
        and `crystal_radius` (250 mm).

        Run cache: `cache_dir` ('XSpect_processed'), `cache_results` (True),
        `cache_omit_derivable` (True, leaves the per-batch `_reduced_err` arrays
        out of the cache), `increment` and `cache_method` (None until a batch
        driver records them) and `sample` (optional label written into each run
        cache).
        """
        self.verbose = verbose
        self.status = []
        self.status_datetime = []
        self.filters = []
        self.keys = []
        self.friendly_names = []
        self.runs = []
        self.run_shots = {}
        self.run_shot_ranges = {}
        self.analyzed_runs = []

        self.use_droplets = False
        self.xes_line='kbeta'
        self.crystal_detector_distance=50.6
        self.crystal_d_space=0.895
        self.crystal_radius=250
        self.adu_cutoff=3.0
        self.rois=[[0,None]]
        self.mintime=None
        self.maxtime=None
        self.numpoints=None
        self.time_step=None
        self.time_bins=None  # built from mintime/maxtime and numpoints or time_step in primary_analysis
        self.filters=[]
        self.key_epix=['epix_2/ROI_0_area']
        self.friendly_name_epix=['epix']
        self.angle=0.0
        self.end_index=None
        self.start_index=0
        self.transpose=False
        self.lxt_key='lxt_ttc'
        self.import_roi=None
        self.combine_rois=True
        self.keys_to_save=['start_index','end_index','run_file','run_number','verbose','status','status_datetime','epix_ROI_1_summed','epix_summed','run_shots','total_shots']
        self.patch_mode='average'
        self.arbitrary_filter=False
        self.hitfind=False
        # Normalization channel: False uses the ipm key, True the summed epix10k2M scattering
        self.scattering=False

        # Per-run result cache. Primary analysis writes one file per run into
        # cache_dir so that adding a run later only processes the new run; see
        # primary_analysis_cached.
        self.cache_dir='XSpect_processed'
        self.cache_results=True
        # Leave the derivable per-batch _err arrays out of the cache; they are
        # std*sqrt(bincount) and nothing reads them back. Roughly a quarter of the
        # file on a real XES run. Set False to cache them anyway.
        self.cache_omit_derivable=True
        self.increment=None
        self.cache_method=None
        # Optional sample name written into each run cache, so that cache_inventory
        # can group runs by sample and merges refuse to mix samples. A label only:
        # it is not part of the cache config. Existing caches can be tagged with
        # XESAnalysis.tag_run_caches.
        self.sample=None

    def aggregate_statistics(self):
        """
        Total the per-batch shot counts of `analyzed_runs` by run number.

        Sums every entry of each result's `run_shots` dict ('Total', 'X-ray Total'
        and 'Laser Total' from `get_run_shot_properties`, plus 'XES_Hits' when hit
        finding ran) over all results that share a `run_number`, so the shot
        batches of one run add up to run totals. Adds 'Percent_XES_Hits' =
        XES_Hits / Total * 100 to each run (0 when no hits were recorded). Stores
        the result as `self.run_statistics`, a dict mapping run number to a dict
        of counters; nothing is returned.
        """
        aggregated_stats = defaultdict(lambda: defaultdict(int))
        
        for run in self.analyzed_runs:
            run_number = run.run_number
            run_shots = run.run_shots
            
            for key, value in run_shots.items():
                aggregated_stats[run_number][key] += value

        # Calculate Percent_XES_Hits after aggregation
        for run_number, stats in aggregated_stats.items():
            total = stats.get('Total', 1)
            xes_hits = stats.get('XES_Hits', 0)
            stats['Percent_XES_Hits'] = (xes_hits / total) * 100
        
        aggregated_stats = {run_number: dict(stats) for run_number, stats in aggregated_stats.items()}
        
        setattr(self, 'run_statistics', dict(aggregated_stats))

    def print_run_statistics(self):
        """
        Print the per-run counts collected by `aggregate_statistics`.

        Reads `self.run_statistics`, so `aggregate_statistics` must have been
        called first. Each run is printed as a header line followed by one indented
        line per counter; 'Percent_XES_Hits' is formatted with two decimals and a
        percent sign.
        """
        for run_number, stats in self.run_statistics.items():
            print(f"Run Number: {run_number}")
            for key, value in stats.items():
                if key == 'Percent_XES_Hits':
                    print(f"  {key}: {value:.2f}%")
                else:
                    print(f"  {key}: {value}")
            print()  # Add a newline for better readability
            
    def update_status(self, update):
        """
        Append a message to the status log, with a timestamp.

        Parameters
        ----------
        update : str
            Message appended to `self.status`. The current local time, formatted
            '%Y-%m-%d %H:%M:%S', is appended to `self.status_datetime` alongside
            it. The message is also printed when `self.verbose` is True.
        """
        self.status.append(update)
        self.status_datetime.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if self.verbose:
            print(update)

    def run_parser(self, run_array):
        """
        Expand run range strings into the list of run numbers to analyze.

        Parameters
        ----------
        run_array : list of str
            Strings such as ['162-181 183-190', '193']. They are joined with spaces
            and split on whitespace; a token 'a-b' expands to the inclusive range
            a..b and any other token must parse as an integer.

        Raises
        ------
        ValueError
            If a token is neither an integer nor an 'a-b' range.

        Notes
        -----
        Replaces `self.runs` with the parsed list; it does not append to it.
        """
        self.update_status("Parsing run array.")
        run_string = ' '.join(run_array)
        runs = []
        for run_range in run_string.split():
            if '-' in run_range:
                start, end = map(int, run_range.split('-'))
                runs.extend(range(start, end+1))
            else:
                try:
                    runs.append(int(run_range))
                except ValueError:
                    raise ValueError(f"Invalid input: {run_range}")

        self.runs = runs

    def add_filter(self, shot_type, filter_key, threshold):
        """
        Register a per-shot threshold filter for the primary analysis.

        Parameters
        ----------
        shot_type : {'xray', 'laser', 'simultaneous'}
            Shot mask the filter narrows: all X-ray shots, all laser shots, or
            shots with both.
        filter_key : str
            Friendly name of the per-shot key compared against the threshold, for
            example 'ipm' or 'time_tool_ampl'.
        threshold : float or tuple of float
            A single value keeps shots where the key exceeds it; a (low, high) pair
            keeps shots strictly inside the range. Shots where the key is NaN are
            always dropped.

        Raises
        ------
        ValueError
            If `shot_type` is not one of the three allowed values.

        Notes
        -----
        Appends {'FilterType', 'FilterKey', 'FilterThreshold'} to `self.filters`.
        The filters are applied by `SpectroscopyAnalysis.filter_shots` inside each
        primary analysis after the keys are loaded. Several primary analyses also
        append their own 'delays' range filters to this list on every call.
        """
        self.update_status(f"Adding filter: Shot Type={shot_type}, Filter Key={filter_key}, Threshold={threshold}")
        if shot_type not in ['xray', 'laser', 'simultaneous']:
            raise ValueError('Only options for shot type are xray, laser, or simultaneous.')
        self.filters.append({'FilterType': shot_type, 'FilterKey': filter_key, 'FilterThreshold': threshold})

    def set_key_aliases(self, keys=['tt/ttCorr', 'epics/lxt_ttc', 'enc/lasDelay', 'ipm4/sum', 'tt/AMPL', 'epix_2/ROI_0_area'],
                        names=['time_tool_correction', 'lxt_ttc', 'encoder', 'ipm', 'time_tool_ampl', 'epix']):
        """
        Name the per-shot HDF5 keys to load and the attribute names they get.

        Parameters
        ----------
        keys : list of str, optional
            Dataset paths in the smalldata file, loaded with `load_run_keys`. The
            default is ['tt/ttCorr', 'epics/lxt_ttc', 'enc/lasDelay', 'ipm4/sum',
            'tt/AMPL', 'epix_2/ROI_0_area'].
        names : list of str, optional
            Attribute names set on the run object, one per key. The default is
            ['time_tool_correction', 'lxt_ttc', 'encoder', 'ipm', 'time_tool_ampl',
            'epix']. Some names are read by later steps: 'lxt_ttc', 'encoder' and
            'time_tool_correction' build the delay axis, 'ipm' is the normalization
            channel, and 'energy' and 'energy_E_setpoint' drive the XAS and RIXS
            energy binning.

        Notes
        -----
        Sets `self.keys` and `self.friendly_names`, and resets
        `self.friendly_name_epix` to ['epix']. Warns when 'epix' is among the
        names: the image stack should be named through `key_epix` and
        `friendly_name_epix` instead, which the analyses load separately to limit
        memory use.
        """
        self.update_status("Setting key aliases.")
        if 'epix' in names:
            warnings.warn('If you plan on using delayed key loading for the epix then please define key_epix and friendly_name_epix. And do not load it here for risk of OOM')
        self.friendly_name_epix=['epix']
        self.keys = keys
        self.friendly_names = names

    def primary_analysis_loop(self, experiment, verbose=False):
        """
        Run `primary_analysis` on every run in `self.runs`, one after another.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run files are analyzed.
        verbose : bool, optional
            Passed to `primary_analysis` (default False).

        Notes
        -----
        Stores the returned run objects in `self.analyzed_runs`, in the order of
        `self.runs`. Each run is processed in a single call in this process (no
        Pool); subclasses that take shot indices fall back to the controller's
        `start_index` and `end_index`. `_prepare_runs` is not called, nothing is
        combined or cached, and an exception raised by `primary_analysis`
        propagates. An `XESAnalysis` instance is created but not used.
        """
        analysis = XESAnalysis()
        self.update_status(f"Starting primary analysis loop with experiment={experiment}, verbose={verbose}.")
        analyzed_runs = []
        for run in self.runs:
            analyzed_runs.append(self.primary_analysis(experiment, run, verbose))
        self.analyzed_runs = analyzed_runs
        self.update_status("Primary analysis loop completed.")

    def primary_analysis_parallel_loop(self, cores, experiment, verbose=False):
        """
        Run `primary_analysis` on each run in its own worker process.

        Parameters
        ----------
        cores : int
            Number of processes in the multiprocessing Pool.
        experiment : spectroscopy_experiment
            Experiment whose run files are analyzed.
        verbose : bool, optional
            Passed to `primary_analysis` (default False).

        Notes
        -----
        Calls `_prepare_runs` first, so axes derived on this object (time bins,
        scan or energy setpoints) are pickled into every worker. The runs are
        dispatched with `Pool.imap` through `_primary_analysis_for_run`, shown with
        a tqdm bar, and the results are sorted by (run_number, end_index) into
        `self.analyzed_runs`. If `self.energy_bins` is unset or None and the first
        result carries `energy_bins`, that axis is copied onto this object, since
        attributes set inside a worker never reach it. There is no per-task
        timeout, a worker exception propagates, and nothing is combined or cached.
        """
        self.update_status(f"Starting parallel analysis loop with cores={cores}, experiment={experiment}, verbose={verbose}.")
        # Axes derived inside the workers never reach this object, so build them here first
        self._prepare_runs(experiment, verbose)
        pool = Pool(processes=cores)
        analyzed_runs = []

        with tqdm(total=len(self.runs), desc="Processing Runs", unit="Run") as pbar:
            # imap supplies the run positionally; primary_analysis takes (experiment, run)
            for analyzed_run in pool.imap(partial(self._primary_analysis_for_run, experiment=experiment, verbose=verbose), self.runs):
                pbar.update(1)
                analyzed_runs.append(analyzed_run)

        pool.close()
        pool.join()

        analyzed_runs = [analyzed_run for analyzed_run in sorted(analyzed_runs, key=lambda x: (x.run_number, x.end_index))]
        self.analyzed_runs = analyzed_runs
        # the energy axis a worker derived from the first run's setpoints stays on that run
        if getattr(self, 'energy_bins', None) is None and analyzed_runs and getattr(analyzed_runs[0], 'energy_bins', None) is not None:
            self.energy_bins = analyzed_runs[0].energy_bins
        # every run must have been binned onto one energy grid (see _prepare_energy_axis)
        axes = [getattr(r, 'energy_bins', None) for r in analyzed_runs]
        if any(a is not None for a in axes):
            first = axes[0]
            for r, a in zip(analyzed_runs[1:], axes[1:]):
                if a is None or first is None or np.shape(a) != np.shape(first) or not np.array_equal(a, first):
                    raise ValueError('Run %s was binned onto a different energy axis than run %s; set '
                                     'energy_bins on the controller so that every run shares one grid.'
                                     % (r.run_number, analyzed_runs[0].run_number))
        self.update_status("Parallel analysis loop completed.")
        

    def primary_analysis(self):
        """
        Placeholder; subclasses must implement the per-run analysis.

        Raises
        ------
        AttributeError
            When called without arguments. The placeholder takes no parameters, so
            the drivers' call `primary_analysis(experiment, run, verbose)` on a
            class that has not overridden it raises TypeError instead. Concrete
            controllers define `primary_analysis(experiment, run, verbose=False,
            ...)`, which builds a `spectroscopy_run`, reduces it and returns it.
        """
        raise AttributeError('The primary_analysis must be implemented by the child classes.')

    def _add_generated_filter(self, shot_type, filter_key, threshold):
        """
        Append a shot filter the analysis derives itself, such as the delay-range
        filters that keep shots inside the time axis. It is marked 'Generated' so
        that cache_config records only the filters the user added with add_filter.
        """
        self.filters.append({'FilterType': shot_type, 'FilterKey': filter_key,
                             'FilterThreshold': threshold, 'Generated': True})

    def _static_dispatch(self):
        """True when the recorded per-batch method is a static one, which needs no time axis."""
        return (self.cache_method or '').startswith('primary_analysis_static')

    def _prepare_energy_axis(self, experiment):
        """
        Set `energy_bins` from the first run's unique mono setpoints when the user
        gave none, which is what primary_analysis does for the first run of the
        serial loop. Done before a Pool starts so that every worker bins onto the
        same grid; otherwise each worker derives its own axis and runs with
        different setpoints cannot be combined.
        """
        if getattr(self, 'energy_bins', None) is not None or not self.runs:
            return
        if 'energy_E_setpoint' not in self.friendly_names:
            return
        f = spectroscopy_run(experiment, self.runs[0])
        f.load_run_keys([self.keys[self.friendly_names.index('energy_E_setpoint')]], ['energy_E_setpoint'])
        if hasattr(f, 'energy_E_setpoint'):
            self.energy_bins = np.unique(getattr(f, 'energy_E_setpoint'))
            self.update_status('Energy axis: %d setpoints of run %s, shared by every run'
                               % (len(self.energy_bins), self.runs[0]))

    def _resolve_time_bins(self):
        """
        Return `time_bins`, building it from mintime/maxtime with numpoints or
        time_step when it was not given directly. time_step takes precedence over
        numpoints, as in the inline code this replaces.
        """
        if self.time_bins is None:
            if self.mintime is None or self.maxtime is None or (self.numpoints is None and self.time_step is None):
                raise ValueError('No time axis: set time_bins, or mintime and maxtime together with '
                                 'numpoints or time_step, before running the analysis.')
            if self.numpoints is not None:
                self.time_bins = np.linspace(self.mintime, self.maxtime, self.numpoints)
            if self.time_step is not None:
                self.time_bins = np.arange(self.mintime, self.maxtime + self.time_step, self.time_step)
        return self.time_bins

    def _primary_analysis_for_run(self, run, experiment, verbose=False):
        """primary_analysis with the run first, the argument order Pool.imap supplies."""
        return self.primary_analysis(experiment, run, verbose=verbose)

    def _crystal_geometry(self, roi_index):
        """
        d-spacing, crystal radius and detector distance for ROI number `roi_index`
        (0-based): from `crystal_dict` (one dict, or one per ROI, else its first entry),
        falling back to the crystal_d_space/crystal_radius/crystal_detector_distance
        defaults when no crystal_dict is set.
        """
        crystal = getattr(self, 'crystal_dict', None)
        if isinstance(crystal, list) and crystal:
            entry = crystal[roi_index] if len(crystal) == len(self.roi_list) else crystal[0]
        elif isinstance(crystal, dict) and crystal:
            entry = crystal
        else:
            return self.crystal_d_space, self.crystal_radius, self.crystal_detector_distance
        d_space = vonHamos().dspacing(entry['crystal'], entry['h'], entry['k'], entry['l'])
        return d_space, entry['radius'], entry['detector_distance']

    def primary_analysis_range(self, experiment, run, shot_ranges, verbose=False, method=None):
        """
        Analyze one inclusive shot range of a run, trapping any exception.

        This is the task that `primary_analysis_parallel_range` submits to the
        Pool, one per entry of `run_shot_ranges`.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number.
        shot_ranges : tuple of int
            (first, last) shot indices, both inclusive, as produced by
            `break_into_shot_ranges`. The analysis is called with
            start_index=first and end_index=last + 1, because `spectroscopy_run`
            slices [start_index:end_index).
        verbose : bool, optional
            Passed through (default False).
        method : callable, optional
            Per-batch analysis to call instead of `self.primary_analysis`, for
            example `primary_analysis_static`. It is called with the keyword
            arguments run, experiment, start_index, end_index and verbose.

        Returns
        -------
        spectroscopy_run or dict
            The analyzed batch, or {'error': str(exception), 'run': run,
            'shot_ranges': shot_ranges} if anything raised. The caller logs such
            dicts and leaves the batch out of `analyzed_runs`.
        """
        try:
            if method is None:
                method = self.primary_analysis 
            start, end = shot_ranges
            # break_into_shot_ranges hands out inclusive (first, last) shot indices while
            # spectroscopy_run slices [start_index:end_index), so pass last + 1: with
            # end_index=end every batch silently dropped its final shot.
            return method(run=run, experiment=experiment, start_index=start, end_index=end + 1, verbose=verbose)
        except Exception as e:
            # Return or log the exception with enough details
            return {"error": str(e), "run": run, "shot_ranges": shot_ranges}

    def _prepare_runs(self, experiment, verbose=False):
        """
        Work out anything the shot batches of a run must share, before they are
        dispatched. The controller is pickled into every worker, so whatever is
        set on self here reaches each batch. Nothing to do by default.
        """
        pass

    def combine_analyzed_runs(self, analysis, average_laser_off=False):
        """Aggregate `analyzed_runs`. Overridden where the binning is not in time."""
        return analysis.combine_runs(self, average_laser_off=average_laser_off)

    def parse_run_shots(self, experiment, verbose=False):
        """
        Count the shots of every run in `self.runs`.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run files are read.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).

        Notes
        -----
        Opens each run whole (start_index 0, no end_index) and takes the length of
        'lightStatus/xray' through `get_run_shot_properties`. Stores the counts as
        `self.run_shots`, a dict mapping run number to total shots, which
        `break_into_shot_ranges` consumes. This is a different object from the
        `run_shots` dict of counters that each `spectroscopy_run` carries.
        """
        self.update_status("Parsing run shots.")
        run_shots_dict = {}
        for run in self.runs:
            # Count the whole run: break_into_shot_ranges truncates to the inclusive
            # end_index. Passing end_index here counted exclusively, which lost the
            # final shot before the ranges were even built.
            f = spectroscopy_run(experiment, run, verbose=verbose)
            f.get_run_shot_properties()
            run_shots_dict[run] = f.total_shots
        self.run_shots = run_shots_dict
        self.update_status("Run shots parsed.")

    def break_into_shot_ranges(self, increment):
        """
        Split every counted run into inclusive shot ranges of `increment` shots.

        Parameters
        ----------
        increment : int
            Shots per batch. The last batch of a run may be shorter.

        Notes
        -----
        Reads `self.run_shots` (from `parse_run_shots`). When `self.end_index` is
        set and not -1, a run is truncated to end_index + 1 shots so the shot at
        `end_index` is included; `self.start_index` is not used and every run
        starts at shot 0. Each range is a (first, last) pair with both ends
        inclusive. The result is stored as `self.run_shot_ranges`, a NumPy object
        array of (run, (first, last)) entries flattened over the runs in
        `self.run_shots` order; `primary_analysis_parallel_range` submits one task
        per entry.
        """
        self.update_status(f"Breaking into shot ranges with increment {increment}.")
        run_shot_ranges_dict = {}

        for run, total_shots in self.run_shots.items():
            run_shot_ranges = []
            min_index = 0

            if self.end_index is not None and self.end_index != -1:
                total_shots = min(self.end_index + 1, total_shots)  # Including final shot

            while min_index < total_shots:
                max_index = min(min_index + increment - 1, total_shots - 1)  # Calculate max_index
                run_shot_ranges.append((min_index, max_index))
                min_index = max_index + 1  # Move to the next index right after current max_index

            run_shot_ranges_dict[run] = run_shot_ranges

        self.run_shot_ranges = run_shot_ranges_dict
        self.update_status("Shot ranges broken.")

        flat_list = [(run, (shot_range[0], shot_range[1])) for run, shot_ranges in run_shot_ranges_dict.items() for shot_range in shot_ranges]
        self.run_shot_ranges = np.array(flat_list, dtype=object)



    def _cache_analyzed_runs(self, analysis, experiment):
        """
        Write one cache file per fully-processed run.

        A batch that timed out or raised is dropped from `analyzed_runs` with only a
        status line to show for it, so a run can finish looking healthy while being
        quietly short of shots. Compare what came back against what was submitted
        and refuse to cache any run that falls short, since a partial cache would
        otherwise be reused indefinitely.

        Parameters
        ----------
        analysis : SpectroscopyAnalysis
            Supplies the cache helpers.
        experiment : spectroscopy_experiment
            Recorded as provenance and used to build the cache filenames.

        Returns
        -------
        list of str
            Paths written.
        """
        expected = Counter(int(run) for run, shot_range in self.run_shot_ranges)

        found = defaultdict(list)
        for batch in self.analyzed_runs:
            found[int(batch.run_number)].append(batch)

        written = []
        self.cache_refused_runs = []
        # every submitted run, including those with no surviving batch at all
        for run in sorted(set(expected) | set(found)):
            n_found = len(found.get(run, []))
            n_expected = expected.get(run, n_found)
            if n_found < n_expected:
                self.update_status(
                    f"NOT caching run {run}: only {n_found} of {n_expected} shot batches "
                    f"came back. Check this log for timeouts and raise tasktimeout; "
                    f"caching now would make the shortfall permanent.")
                self.cache_refused_runs.append((run, n_found, n_expected))
                continue
            written.append(analysis.save_run_cache(
                self, run, found.get(run, []), cache_dir=self.cache_dir,
                experiment=experiment, complete=True, n_expected=n_expected,
                omit_suffixes=None if self.cache_omit_derivable else ()))
        return written

    def primary_analysis_cached(self, cores, experiment, increment, runs=None, verbose=False,
                                method=None, tasktimeout=30, average_laser_off=False,
                                force=False, allow_mixed_samples=False):
        """
        Process only the runs that are not already cached, then merge them all.

        This is the entry point that makes adding a run cheap: every run whose cache
        is present, current and complete is loaded from disk, only the rest go
        through `primary_analysis_parallel_range`, and the whole set is then
        aggregated once. Runs are processed one at a time, which also keeps a single
        slow run's timeout from costing the whole set.

        Parameters
        ----------
        cores : int
            Worker processes for the runs that need processing.
        experiment : spectroscopy_experiment
            The experiment being analyzed.
        increment : int
            Shots per batch.
        runs : list, optional
            Runs to analyze. Defaults to `self.runs`.
        verbose : bool, optional
            Passed through to the primary analysis.
        method : callable, optional
            Alternative per-batch analysis, passed through.
        tasktimeout : int, optional
            Per-batch timeout in seconds, passed through. The default of 30 is
            easily exceeded by large batches; raise it if runs are being dropped.
        average_laser_off : bool, optional
            Passed to `combine_runs` through the merge.
        force : bool, optional
            Reprocess every run even if a usable cache exists.
        allow_mixed_samples : bool, optional
            Permit runs tagged with different samples, or with a sample other than
            `self.sample`. Checked before any processing, so a refusal costs nothing.

        Returns
        -------
        BatchAnalysis
            This object, carrying the merged batches and combined results.
        """
        analysis = XESAnalysis()
        requested = list(self.runs if runs is None else runs)
        if not requested:
            raise ValueError('No runs requested: set self.runs or pass runs=[...].')

        # Must match what primary_analysis_parallel_range records, and must be set
        # before the first cache lookup: otherwise the current config would lack
        # increment while every cached payload carries it, and every run would
        # look like a miss.
        self.increment = increment
        self.cache_method = method.__name__ if method is not None else 'primary_analysis'

        # Build the axes (time bins, scan or energy setpoints) on this object now: the
        # cache config compared below must record what the batches will actually use,
        # and anything derived inside a Pool worker never comes back to this object.
        saved_runs, self.runs = self.runs, requested
        try:
            self._prepare_runs(experiment, verbose)
        finally:
            self.runs = saved_runs

        # Refuse a mixed-sample request before spending the Pool on it. A run tagged
        # with another sample is refused even when it is about to be reprocessed:
        # retagging is done explicitly, with tag_run_caches.
        samples = {}
        for run in requested:
            path = analysis.cache_path(self, run, cache_dir=self.cache_dir, experiment=experiment)
            try:
                samples[run] = analysis._normalize_sample(analysis.load_run_cache(path).get('sample'))
            except Exception:
                samples[run] = None
        analysis.check_samples(samples, allow_mixed_samples=allow_mixed_samples,
                                expected=self.sample, context='runs %s' % requested)

        to_process = []
        for run in requested:
            if force:
                to_process.append(run)
                continue
            usable, path, reason = analysis.cache_entry_status(self, run,
                                                               cache_dir=self.cache_dir,
                                                               experiment=experiment)
            if usable:
                self.update_status(f"Run {run}: using cache {path}")
            else:
                self.update_status(f"Run {run}: reprocessing ({reason})")
                to_process.append(run)

        if to_process:
            # primary_analysis_parallel_range overwrites all of these. Restore them
            # so an exception part-way through leaves the object as it was found,
            # rather than scoped to a single run with a partial batch list.
            saved = (self.runs, self.run_shots, self.run_shot_ranges,
                     self.analyzed_runs, self.cache_results)
            refused = []
            try:
                self.cache_results = True
                for run in to_process:
                    self.runs = [run]
                    # combine=False: a per-run aggregate would only be overwritten
                    # by the merge below, and leaving partial summed arrays on the
                    # object is worse than leaving none.
                    self.primary_analysis_parallel_range(cores, experiment, increment,
                                                         verbose=verbose, method=method,
                                                         tasktimeout=tasktimeout,
                                                         combine=False)
                    refused.extend(getattr(self, 'cache_refused_runs', []))
            finally:
                (self.runs, self.run_shots, self.run_shot_ranges,
                 self.analyzed_runs, self.cache_results) = saved
            if refused:
                # Merging now would quietly fall back to whatever cache these runs had
                # before (or fail with 'no cache'), so stop with the real reason.
                raise RuntimeError(
                    'Not every shot batch came back for run(s) %s, so they were not cached: %s. '
                    'Raise tasktimeout or check the status log for batch errors. No merge was done.'
                    % ([r for r, _, _ in refused],
                       '; '.join('run %s: %d of %d batches' % item for item in refused)))
        else:
            self.update_status('Every requested run was already cached.')

        self.runs = requested

        return analysis.merge_run_caches(self, runs=requested, cache_dir=self.cache_dir,
                                         experiment=experiment,
                                         average_laser_off=average_laser_off,
                                         allow_mixed_samples=allow_mixed_samples)

    def primary_analysis_parallel_range(self, cores, experiment, increment, start_index=None, end_index=None, verbose=False, method=None, tasktimeout=30, combine=True):
        """
        Analyze all runs in shot batches on a Pool, then cache and combine them.

        The main batch driver. Every run in `self.runs` is split into batches of
        `increment` shots, each batch is analyzed by `primary_analysis_range` in a
        worker, and the surviving batches are sorted, optionally written to the
        per-run cache and aggregated with `combine_analyzed_runs`.

        Parameters
        ----------
        cores : int
            Worker processes in the Pool.
        experiment : spectroscopy_experiment
            Experiment whose run files are analyzed.
        increment : int
            Shots per batch. Recorded as `self.increment`, because it sets the
            batch boundaries and so the pooled error bars and the cache config.
        start_index, end_index : int, optional
            Accepted but not used; the shot range of every run comes from
            `self.end_index` through `break_into_shot_ranges`.
        verbose : bool, optional
            Passed to the per-batch analysis (default False).
        method : callable, optional
            Per-batch analysis called instead of `self.primary_analysis`, for
            example `primary_analysis_static`. Its name is recorded as
            `self.cache_method`.
        tasktimeout : int, optional
            Seconds to wait for each batch result (default 30). A batch that times
            out, or that returns an error dict, is written to the status log and
            dropped from `analyzed_runs`; the worker itself is not interrupted and
            the Pool is still joined before returning.
        combine : bool, optional
            Aggregate the batches with `combine_analyzed_runs` (default True).
            Skipped with a status line when no batch survived.

        Notes
        -----
        Sets `self.increment`, `self.cache_method`, `self.run_shots` and
        `self.run_shot_ranges`, calls `_prepare_runs` before the Pool starts, and
        replaces `self.analyzed_runs`. Wall time, bytes read and written and memory
        used (from psutil) are written to the status log. When `self.cache_results`
        is True, `_cache_analyzed_runs` writes one file per run into
        `self.cache_dir` before combining and refuses runs that are missing
        batches. Returns None; the results live on this object.
        """
        analysis = XESAnalysis()
        self.update_status("Starting parallel analysis with shot ranges.")
        # Record what produced these numbers so the cache config is complete:
        # increment sets the batch boundaries and so the pooled error bars, and
        # method= can redirect the per-batch analysis entirely.
        self.increment = increment
        self.cache_method = method.__name__ if method is not None else 'primary_analysis'
        self.parse_run_shots(experiment, verbose)
        self.break_into_shot_ranges(increment)
        self._prepare_runs(experiment, verbose)

        #analyzed_runs = []
        self.analyzed_runs = []
        total_runs = len(self.run_shot_ranges)

        # Start timing the overall process
        start_time = time.time()

        # Start tracking I/O stats
        io_before = psutil.disk_io_counters()
        mem_before = psutil.virtual_memory().used

        errors = []
        total_tasks = 0
        
        self.update_status(f"Starting multiprocessing with Pool using {cores} cores.")

        with Pool(processes=cores) as pool, tqdm(total=total_runs, desc="Processing", unit="Shot_Batch") as pbar:
            run_shot_ranges = self.run_shot_ranges
            results = []
        
            # Submit all tasks to the pool
            for run_shot in run_shot_ranges:
                run, shot_ranges = run_shot
                result = pool.apply_async(self.primary_analysis_range, (experiment, run, shot_ranges, verbose, method))
                results.append((run, shot_ranges, result))  # Store the run and result as tuple
        
            # Use loop to independently monitor tasks status
            # Include error handling for tasks that time out
            for run, shot_ranges, result in results:
                try:
                    output = result.get(timeout=tasktimeout)  # Limit each task to tasktimeout in seconds. Default is 30.
                    # Process any errors as needed
                    if isinstance(output, dict) and 'error' in output:
                        self.update_status(f"Error in processing run {run} and shots {shot_ranges}: {output['error']}")
                        errors.append(output['error'])
                    else:
                        self.analyzed_runs.append(output)
                    pbar.update(1)
                except TimeoutError:
                    self.update_status(f"Task for run {run} shot_ranges {shot_ranges} timed out")
                    errors.append(f"Timeout for run {run}")
        
            pool.close()
            pool.join()

        self.update_status("Parallel analysis with shot ranges completed.")

        self.update_status("Sorting analyzed_runs.")
        self.analyzed_runs = [analyzed_run for analyzed_run in sorted(self.analyzed_runs, key=lambda x: (x.run_number, x.end_index))]

        # End timing the parallel section
        parallel_end_time = time.time()

        # End timing the overall process
        end_time = time.time()

        # Calculate I/O statistics
        io_after = psutil.disk_io_counters()
        read_bytes = io_after.read_bytes - io_before.read_bytes
        write_bytes = io_after.write_bytes - io_before.write_bytes

        mem_after = psutil.virtual_memory().used
        memory_used = mem_after - mem_before

        # Calculate useful statistics
        total_time = end_time - start_time
        parallel_time = parallel_end_time - start_time
        time_per_run = parallel_time / total_runs if total_runs > 0 else 0
        time_per_core = parallel_time / cores if cores > 0 else 0
        runs_per_core = total_runs / cores if cores > 0 else 0

        # Update status with statistics
        self.update_status(f"---Parallel-Analysis-Stats---")
        self.update_status(f"Total time: {total_time:.2f} seconds.")
        self.update_status(f"Parallel time (processing): {parallel_time:.2f} seconds.")
        self.update_status(f"Time per batch (on average): {time_per_run:.2f} seconds.")
        self.update_status(f"Time per core (on average): {time_per_core:.2f} seconds.")
        self.update_status(f"Batches per core (on average): {runs_per_core:.2f}.")
        self.update_status(f"Read bytes: {read_bytes / (1024 ** 2):.2f} MB.")
        self.update_status(f"Write bytes: {write_bytes / (1024 ** 2):.2f} MB.")
        self.update_status(f"Memory used: {memory_used / (1024 ** 2):.2f} MB.")
        if errors:
            self.update_status(f"Errors encountered during parallel processing: {len(errors)}")
        self.update_status(f"------------------------------") 

        # Cache before combining: the Pool is the expensive part, so a failure in
        # the aggregation should cost the aggregation and not the processing.
        if self.cache_results:
            self.update_status(f"Caching per-run results to {self.cache_dir}.")
            self._cache_analyzed_runs(analysis, experiment)

        if combine:
            if self.analyzed_runs:
                self.update_status(f"Combining analyzed_runs for each ROI.")
                self.combine_analyzed_runs(analysis)
            else:
                # combine_runs indexes runs[0]; without this an all-timeout run
                # surfaces as a bare IndexError from inside the aggregation.
                self.update_status("No shot batches survived; skipping combine_runs.")

        self.update_status(f"Analysis completed!")

    def saveobject(self, filename):
        """
        Pickle this controller to a timestamped file.

        Parameters
        ----------
        filename : str
            Path prefix. The file written is
            '<filename>_<YYYY-MM-DD_HHMMSS>.pkl', using the highest pickle
            protocol.

        Notes
        -----
        Everything on the object is pickled, including `analyzed_runs`.
        """
        filename =  str(filename) + '_' + datetime.now().strftime("%Y-%m-%d_%H%M%S") + '.pkl'
        with open(filename, 'wb') as file:
            pickle.dump(self, file, -1)



class XESBatchAnalysis(BatchAnalysis):
    """
    Time-resolved XES controller with a single spatially reduced ROI.

    Earlier form of the XES analysis: the detector stack is reduced to one
    combined ROI (`epix_ROI_1`) and summed over pixels before the shots are
    split by laser arm and binned in time. `_prepare_runs` builds the time axis
    on the controller so that shot batches share it. The subclass
    `XESBatchAnalysisRotation` overrides `primary_analysis` with the per-ROI,
    rotation-aware version that the documented workflows use; see the notes on
    `primary_analysis` here.
    """
    def __init__(self):
        """
        Initialize with the `BatchAnalysis` defaults.

        Calls `BatchAnalysis.__init__()` without arguments, so `verbose` is False;
        no further attributes are set here.
        """
        super().__init__()

    def _prepare_runs(self, experiment, verbose=False):
        """
        Build the time axis on this object before the shot batches are dispatched.

        Skipped when the batch driver was pointed at a static per-batch method
        (primary_analysis_static, primary_analysis_static_laser), which bins
        nothing in time.
        """
        if self._static_dispatch():
            return
        self._resolve_time_bins()

 
    
    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
        """
        Time-binned XES spectra of one run or shot batch, single combined ROI.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        start_index, end_index : int, optional
            Shot range [start_index, end_index); default to `self.start_index` and
            `self.end_index`.

        Returns
        -------
        spectroscopy_run
            The run object, if the call sequence completes, carrying
            `epix_ROI_1_simultaneous_laser_time_binned` and
            `epix_ROI_1_xray_not_laser_time_binned` with their `_bincount`, `_std`,
            `_err` and `_normalized` companions, `time_bins`, `delays` and
            `kbeta_energy` (eV, from the crystal_* defaults). Keys are not purged.

        Notes
        -----
        Sequence of calls: resolve the time axis, load `keys` and the `key_epix`
        stack, spatially reduce `epix` over `rois` into `epix_ROI_1`, zero pixels
        below `adu_cutoff`, split by laser arm, bin the delays onto `time_bins`
        using `self.lxt_key`, sum per bin, area-normalize, close the HDF5 handle,
        build the energy axis and finally apply `filters` to the shot masks. As
        written, the `reduce_detector_spatial` call passes an `adu_cutoff` keyword
        that method does not accept, so the call raises TypeError before any
        binning is done; `XESBatchAnalysisRotation.primary_analysis` is the
        overriding implementation.
        """
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0
        self._resolve_time_bins()
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        f.load_run_keys(self.keys,self.friendly_names)
        f.load_run_key_delayed(self.key_epix,self.friendly_name_epix)
        f.get_run_shot_properties()
        analysis=XESAnalysis()
        analysis.reduce_detector_spatial(f,'epix', rois=self.rois,adu_cutoff=self.adu_cutoff)
        analysis.filter_detector_adu(f,'epix',adu_threshold=self.adu_cutoff)
        analysis.union_shots(f,'epix_ROI_1',['simultaneous','laser'])
        analysis.separate_shots(f,'epix_ROI_1',['xray','laser'])
        self.bins=self.time_bins
        analysis.time_binning(f,self.bins,lxt_key=self.lxt_key)
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])
        analysis.reduce_detector_temporal(f,'epix_ROI_1_simultaneous_laser','timing_bin_indices_simultaneous_laser',average=False)
        analysis.reduce_detector_temporal(f,'epix_ROI_1_xray_not_laser','timing_bin_indices_xray_not_laser',average=False)
        analysis.normalize_xes(f,'epix_ROI_1_simultaneous_laser_time_binned')
        analysis.normalize_xes(f,'epix_ROI_1_xray_not_laser_time_binned')   
        if getattr(self, 'pixels_to_patch', None) is not None:
            analysis.pixels_to_patch=self.pixels_to_patch
        f.close_h5()
        analysis.make_energy_axis(f,f.epix_ROI_1.shape[1],A=self.crystal_detector_distance,R=self.crystal_radius,d=self.crystal_d_space)
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold'])                                                                      
        
        return f
    
class XESBatchAnalysisRotation(XESBatchAnalysis):
    """
    Per-ROI, time-resolved XES controller; the documented XES workflow.

    Loads the detector stack named by `key_epix`, cuts it into the column ROIs
    in `rois` (combined into `epix_ROI_1`, or one `epix_ROI_<n>` per ROI when
    `combine_rois` is False), zeroes pixels below `adu_cutoff`, patches
    `pixels_to_patch`, rotates each ROI by `angle`, splits the shots by laser
    arm and sums the emission spectra per time bin, with an energy axis per ROI
    from `crystal_dict` or the crystal_* defaults. Optional droplet
    reconstruction (`use_droplets`) and hit finding (`hitfind`). Normally
    driven through `primary_analysis_parallel_range`, whose `method=` argument
    selects `primary_analysis_static` or `primary_analysis_static_laser` for
    spectra without time resolution. `hit_find` is a per-shot intensity
    diagnostic and `append_arbitrary_filtering` writes a shot mask into the
    run files.
    """
    def __init__(self):
        """
        Initialize with the `XESBatchAnalysis` defaults.

        Calls the parent constructor without arguments; no further attributes are
        set here.
        """
        super().__init__()

    def normalized_spectrum_scatter(self, f, reduced_key, indices_key):
        """Per-bin spread of the per-shot *area-normalized* spectra.

        The final data product is an area-normalized spectrum, and area
        normalization cancels the X-ray intensity jitter that dominates the raw
        per-shot spread. Normalizing each shot first and then taking the spread
        carries that cancellation, and the correlation with the normalizer, for free -
        there is no covariance term left to track by hand.

        Must be called while `f.<reduced_key>` still holds the per-shot spectra, i.e.
        before the temporal reduction overwrites nothing but also before
        purge_all_keys drops them. Bins with fewer than two shots come back as NaN.

        Returns the array and also sets it as `<reduced_key>_norm_std`, which
        XESAnalysis.normalize_xes picks up to build `_normalized_std`.
        """
        spectra = getattr(f, reduced_key)
        indices = getattr(f, indices_key)
        n_bins = len(f.time_bins)

        area = np.nansum(spectra, axis = 1)
        normalized = spectra / np.where(area != 0, area, np.nan)[:, np.newaxis]

        norm_std = np.full((n_bins, spectra.shape[1]), np.nan)
        for i in np.arange(n_bins):
            mask = (indices == i)
            if np.sum(mask) > 1:
                norm_std[i] = np.nanstd(normalized[mask], axis = 0)

        setattr(f, reduced_key + '_norm_std', norm_std)
        return norm_std

    def append_arbitrary_filtering(self,xes_experiment,verbose=False,basepath='.'):
        """
        Write an 'arbitrary_filter' shot mask into each run's HDF5 file.

        Parameters
        ----------
        xes_experiment : spectroscopy_experiment
            Experiment whose run files are modified.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        basepath : str, optional
            Directory holding one text file per run named '<run:03d>_indices.txt'
            (default '.'), each a list of integer shot indices to keep.

        Notes
        -----
        For every run in `self.runs` the smalldata file is opened in append mode,
        an existing 'arbitrary_filter' dataset is deleted, and a new float dataset
        of length total_shots is written with 1 at the listed indices and 0
        elsewhere. This modifies the run files in place.
        `spectroscopy_run.set_arbitrary_filter` reads the dataset back when
        `self.arbitrary_filter` is True in `primary_analysis_static`.
        """
        for run in self.runs:
            f=spectroscopy_run(xes_experiment,run,verbose=verbose,start_index=0,end_index=None)
            f.run_file
            f.get_run_shot_properties()
            target_file=f'{basepath}/{run:03d}_indices.txt'
            arbfil=np.loadtxt(target_file,dtype=int)
            with h5py.File(f.run_file, 'a') as hf:
                if 'arbitrary_filter' in hf:
                    del hf['arbitrary_filter']
                insert_filter = np.zeros(f.total_shots)
                insert_filter[arbfil] = 1
                hf.create_dataset('arbitrary_filter', data=insert_filter)
                self.update_status(f'Arbitrary filter appended to hdf5 file: {f.run_file} using {target_file}')
    def primary_analysis_static_parallel_loop(self, cores, experiment, verbose=False):
        """
        Run `primary_analysis_static` on each whole run in its own worker.

        Parameters
        ----------
        cores : int
            Worker processes in the Pool.
        experiment : spectroscopy_experiment
            Experiment whose run files are analyzed.
        verbose : bool, optional
            Passed to `primary_analysis_static` (default False).

        Notes
        -----
        `Pool.imap` passes each run positionally, which matches the run-first
        signature of `primary_analysis_static`. Results are sorted by (run_number,
        end_index) into `self.analyzed_runs`. The nested `callback` is defined but
        not used. No timeout, no `_prepare_runs`, no caching and no combine step.
        """
        self.update_status(f"Starting parallel analysis loop with cores={cores}, experiment={experiment}, verbose={verbose}.")
        pool = Pool(processes=cores)
        analyzed_runs = []

        def callback(result):
            """
            Append a worker result to the enclosing `analyzed_runs` list.

            Defined for use as a Pool callback but never registered; the loop appends
            the `imap` results directly.
            """
            analyzed_runs.append(result)

        with tqdm(total=len(self.runs), desc="Processing Runs", unit="Run") as pbar:
            for analyzed_run in pool.imap(partial(self.primary_analysis_static, experiment=experiment, verbose=verbose), self.runs):
                pbar.update(1)
                analyzed_runs.append(analyzed_run)

        pool.close()
        pool.join()

        analyzed_runs = [analyzed_run for analyzed_run in sorted(analyzed_runs, key=lambda x: (x.run_number, x.end_index))]
        self.analyzed_runs = analyzed_runs
        self.update_status("Parallel analysis loop completed.")

    def primary_analysis_static(self, run, experiment, verbose=False, start_index=None,end_index=None):
        """
        Static (not time-resolved) XES spectrum of one run or shot batch.

        Note the argument order, run before experiment: it is what lets
        `primary_analysis_static_parallel_loop` pass the run positionally, and
        `primary_analysis_range` calls it with keyword arguments.

        Parameters
        ----------
        run : int
            Run number.
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        start_index, end_index : int, optional
            Shot range [start_index, end_index); default to `self.start_index` and
            `self.end_index`.

        Returns
        -------
        spectroscopy_run
            Purged down to `self.keys_to_save`: `epix` (the shot-summed, optionally
            transposed, patched and rotated image), `epix_ROI_1` (that image summed
            over the columns of `rois`, a 1D spectrum), `run_shots`, `sum_images`
            when hit finding ran, and the bookkeeping keys.

        Notes
        -----
        Loads `keys` and the `key_epix` stack (restricted to the `import_roi`
        columns while loading), applies `filters` to the shot masks, then keeps
        only X-ray shots in `epix` in place, or X-ray shots flagged by the file's
        'arbitrary_filter' dataset when `self.arbitrary_filter` is True. Pixels
        below `adu_cutoff` are zeroed. With `hitfind`, shots whose summed image is
        not above median - 1 std are dropped, and `run_shots['XES_Hits']` and
        `sum_images` are recorded. The stack is summed over shots, optionally
        transposed, patched along axis 0 with `pixels_to_patch` in `patch_mode`,
        rotated by `angle` degrees, and reduced over `rois` into `epix_ROI_1`.
        Extends `self.keys_to_save` in place on every call. No energy axis is
        built.
        """
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        f.load_run_keys(self.keys,self.friendly_names)
        f.load_run_key_delayed(self.key_epix,self.friendly_name_epix,rois=self.import_roi)
        f.get_run_shot_properties()
        analysis=XESAnalysis()
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold']) 
        if self.arbitrary_filter:
            f.set_arbitrary_filter()
            analysis.union_shots(f,'epix',['xray','arbitrary_filter'],new_key=False)
        else:
            analysis.union_shots(f,'epix',['xray','xray'],new_key=False)     
        analysis.filter_detector_adu(f,'epix',adu_threshold=self.adu_cutoff)

  
        if self.hitfind:
            from XSpect.XSpect_Processor import HitFinding
            f.update_status(f'Starting hit finding')
            hits,mean_sum,std_sum,threshold,sum_images=HitFinding.basic_detect(f.epix,cutoff_multiplier=1)
            f.update_status(f'Hit finding on epix. Hits found: {str(len(hits))}, median: {str(mean_sum)}, std: {std_sum}, threshold: {threshold}')
            f.epix=f.epix[hits]
            f.update_status(f'Applying Hits to ePix detector. New size {str(np.shape(f.epix)[0])}')
            f.run_shots['XES_Hits']=len(hits)
            f.sum_images=sum_images
        analysis.reduce_detector_shots(f,'epix',purge=False,new_key=False)
        if self.transpose:
            f.epix=np.transpose(f.epix)
        if hasattr(self, 'pixels_to_patch'):
            analysis.pixels_to_patch=self.pixels_to_patch     
            analysis.patch_pixels(f,'epix',axis=0,mode=self.patch_mode)
        if self.angle!=0:
            #f.epix=rotate(f.epix, angle=self.angle, axes=[1,2])
            f.epix=rotate(f.epix, angle=self.angle, axes=[0,1])
        analysis.reduce_detector_spatial(f,'epix', rois=self.rois,combine=True,purge=False)
        self.keys_to_save.extend(['start_index','end_index','run_file','run_number','verbose','status','status_datetime','epix_ROI_1','sum_images','epix','all_epix','run_shots'])

        f.purge_all_keys(self.keys_to_save)
        #analysis.make_energy_axis(f,f.epix.shape[1],d=self.crystal_d_space,R=self.crystal_radius,A=self.crystal_detector_distance)
        return f
    
    def primary_analysis_static_laser(self, run, experiment, verbose=False, start_index=None, end_index=None):
        """
        Static XES spectra split by laser arm for one run or shot batch.

        Parameters
        ----------
        run : int
            Run number (run comes before experiment, as in
            `primary_analysis_static`).
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        start_index, end_index : int, optional
            Shot range [start_index, end_index); default to `self.start_index` and
            `self.end_index`.

        Returns
        -------
        spectroscopy_run
            Purged down to `self.keys_to_save`: `epix` and `epix_ROI_1` (all
            shots), `epix_simultaneous_laser_ROI_1` (laser on) and
            `epix_xray_not_laser_ROI_1` (laser off) spectra, `run_shots`,
            `sum_images` when hit finding ran, and the bookkeeping keys.

        Notes
        -----
        Loads `keys` and the `key_epix` stack (restricted to `import_roi`),
        applies `filters`, zeroes pixels below `adu_cutoff`, then builds
        `epix_simultaneous_laser` and `epix_xray_not_laser` from the shot masks.
        For each of `epix`, `epix_simultaneous_laser` and `epix_xray_not_laser`:
        optional hit finding (summed image above 100 and above median - 1 std; the
        count is stored as `run_shots['XES_Hits_<key>']` and `sum_images` is
        overwritten each time), sum over shots, optional transpose, pixel patching
        along axis 0, rotation by `angle` degrees and reduction over `rois` into
        `<key>_ROI_1`. The arbitrary filter is not applied here (commented out).
        Extends `self.keys_to_save` in place on every call.
        """
        if end_index is None:
            end_index = self.end_index
        if start_index is None:
            try:
                start_index = self.start_index
            except AttributeError:
                start_index = 0
    
        f = spectroscopy_run(experiment, run, verbose=verbose, start_index=start_index, end_index=end_index)
        f.load_run_keys(self.keys, self.friendly_names)
        f.load_run_key_delayed(self.key_epix, self.friendly_name_epix, rois=self.import_roi)
        f.get_run_shot_properties()
    
        analysis = XESAnalysis()
        for fil in self.filters:
            analysis.filter_shots(f, fil['FilterType'], fil['FilterKey'], fil['FilterThreshold'])
        ##arbitrary filters can't work because it calls union shots. which lowers the size of the epix shot array. then mismatches xray laser array
        #if self.arbitrary_filter:
        #    f.set_arbitrary_filter()
        #    analysis.union_shots(f, 'epix', ['xray', 'arbitrary_filter'], new_key=False)
        #else:
            #analysis.union_shots(f, 'epix', ['xray', 'xray'], new_key=False)
        analysis.filter_detector_adu(f, 'epix', adu_threshold=self.adu_cutoff)
        
        # Laser specific logic
        analysis.union_shots(f, 'epix', ['simultaneous', 'laser'])
        analysis.separate_shots(f, 'epix', ['xray', 'laser'])
    
        self.keys_to_save.extend(['epix_simultaneous_laser_ROI_1', 'epix_xray_not_laser_ROI_1'])
    

        # Ensure 'epix', 'epix_simultaneous_laser', and 'epix_xray_not_laser' go through the same steps
        for key in ['epix', 'epix_simultaneous_laser', 'epix_xray_not_laser']:
            if self.hitfind:
                from XSpect.XSpect_Processor import HitFinding
                f.update_status(f'Starting hit finding')
                hits, mean_sum, std_sum, threshold, sum_images = HitFinding.basic_detect(getattr(f, key), cutoff_multiplier=1, absolute_threshold=100)
                f.update_status(f'Hit finding on {key}. Hits found: {str(len(hits))}, median: {str(mean_sum)}, std: {std_sum}, threshold: {threshold}')
                setattr(f, key, getattr(f, key)[hits])
                f.update_status(f'Applying Hits to {key} detector. New size {str(np.shape(getattr(f, key))[0])}')
                f.run_shots[f'XES_Hits_{key}'] = len(hits)
                f.sum_images = sum_images

            analysis.reduce_detector_shots(f, key, purge=False, new_key=False)
    
            if self.transpose:
                setattr(f, key, np.transpose(getattr(f, key)))
    
            if hasattr(self, 'pixels_to_patch'):
                analysis.pixels_to_patch = self.pixels_to_patch
                analysis.patch_pixels(f, key, axis=0, mode=self.patch_mode)
    
            if self.angle != 0:
                setattr(f, key, rotate(getattr(f, key), angle=self.angle, axes=[0, 1]))
            analysis.reduce_detector_spatial(f, key, rois=self.rois, combine=True, purge=False)
    
        self.keys_to_save.extend(['start_index', 'end_index', 'run_file', 'run_number', 'verbose', 'status', 'status_datetime', 'epix_ROI_1', 'sum_images', 'epix', 'all_epix', 'run_shots'])
        f.purge_all_keys(self.keys_to_save)
        return f
        
    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
        """
        Time-binned, per-ROI XES spectra of one run or shot batch.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        start_index, end_index : int, optional
            Shot range [start_index, end_index); default to `self.start_index` and
            `self.end_index`, and are written back to those attributes.

        Returns
        -------
        spectroscopy_run
            Purged down to `self.keys_to_save`. For every ROI in `self.roi_list`
            ('epix_ROI_1', or one per ROI when `combine_rois` is False) and for
            each arm label `<roi>_simultaneous_laser_reduced` (laser on) and
            `<roi>_xray_not_laser_reduced` (laser off): `_time_binned` (sum of the
            per-shot spectra in each time bin, shape (time bins, pixels)),
            `_bincount`, `_std`, `_err` and `_norm_std`; plus `time_bins`,
            `<roi>_energy` (eV), `run_shots` and the bookkeeping keys.

        Notes
        -----
        Steps, in order: resolve `time_bins`; load `keys` and the shot masks;
        build the delay axis in picoseconds from 'lxt_ttc', 'encoder' and
        'time_tool_correction' (the default keys of `time_binning`; `self.lxt_key`
        is not passed) and bin it onto `time_bins`; append two 'delays' range
        filters to `self.filters` (on every call) and apply all filters to the
        shot masks; split `timing_bin_indices` by arm; load the detector either by
        droplet reconstruction (`use_droplets`) or from `key_epix` with
        `import_roi`, then cut `rois` into `epix_ROI_1` or one `epix_ROI_<n>` each;
        set `self.roi_list`. With `hitfind`, `epix`, the `xray`/`laser`/
        `simultaneous` masks and every loaded friendly-name key are cut down to the
        hits (the ROI arrays and `timing_bin_indices` already built are not). Per
        ROI: zero pixels below `adu_cutoff` (skipped with droplets), patch
        `pixels_to_patch` along axis 1, rotate by `angle` degrees (a list gives one
        angle per ROI; a list of the wrong length applies its first entry to all),
        select the shots of each arm, sum over the last image axis and flip the
        pixel axis to get per-shot spectra, record the spread of the
        area-normalized spectra (`normalized_spectrum_scatter`), sum per time bin
        with `reduce_detector_temporal`, and build the energy axis from
        `_crystal_geometry`. `self.keys_to_save` is extended in place with every
        produced key.
        """
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0
        self._resolve_time_bins()
        self.end_index=end_index
        self.start_index=start_index
        
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        analysis=XESAnalysis()

        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        if hasattr(self, 'pixels_to_patch'):
            analysis.pixels_to_patch=self.pixels_to_patch

        ## Make time bins and add filter to remove data outside of time bin limits
        analysis.time_binning(f, self.time_bins)
        self.keys_to_save.extend(['time_bins'])
        self._add_generated_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self._add_generated_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

        ## generate additional filters from those identified at jupyter notebook level
        for fil in self.filters:
            analysis.filter_shots(f, fil['FilterType'], fil['FilterKey'], fil['FilterThreshold'])
    
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])

        ## load detector images, if using droplet reconstruction or if using standard ROIs;
        ## each generates a list of ROIs that will be iterated over for the next steps
        if self.use_droplets:
            analysis.droplet_reconstruction(f, self.key_epix, self.friendly_name_epix, rois = self.rois, shot_range = [self.start_index, self.end_index])
        else:
            f.load_run_key_delayed(self.key_epix,self.friendly_name_epix,rois=self.import_roi,combine = self.combine_rois)
            analysis.apply_roi(f, self.friendly_name_epix[0], rois = self.rois, combine = self.combine_rois)

        self.roi_list = [attr for attr in dir(f) if 'epix_ROI' in attr]
        self.keys_to_save.extend(['roi_list'])

        ## hitfinding
        if self.hitfind:
            from XSpect.XSpect_Processor import HitFinding
            f.update_status(f'Starting hit finding')
            hits,mean_sum,std_sum,threshold,sum_images=HitFinding.basic_detect(f.epix,cutoff_multiplier=1,absolute_threshold=100)
            f.update_status(f'Hit finding on epix. Hits found: {str(len(hits))}, median intensity: {str(mean_sum)}, std: {std_sum}, threshold: {threshold}')
            f.epix=f.epix[hits]
            f.xray=f.xray[hits]
            f.laser=f.laser[hits]
            f.simultaneous=np.logical_and(f.xray,f.laser)
            f.update_status(f'Applying Hits to ePix detector. New size {str(np.shape(f.epix)[0])}')
            for name in self.friendly_names:
                setattr(f, name,getattr(f,name)[hits])
            f.run_shots['XES_Hits']=len(hits)
            f.sum_images=sum_images

        ## iterate of roi list and generate spectra
        for ii, roi in enumerate(self.roi_list):
            if not self.use_droplets:
                analysis.filter_detector_adu(f,roi,adu_threshold=self.adu_cutoff)

            if hasattr(self, 'pixels_to_patch'):
                analysis.patch_pixels(f,roi,axis=1)

            ## rotate ROI, if an angle is supplied for each ROI
            if isinstance(self.angle, list) and (len(self.angle) == len(self.roi_list)):
                if self.angle[ii] !=0:
                    start = time.time()
                    setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[ii], axes = [1,2]))
                    end = time.time()
                    f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[ii], end - start))
            elif isinstance(self.angle, list) and not (len(self.angle) == len(self.roi_list)):
                f.update_status('Length of provided list of angles does not match length of provided ROIs, will apply first angle to all ROIs...')
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[0], axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[0], end - start))
            elif self.angle != 0 and not isinstance(self.angle, list):
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle, axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle, end - start))

            ## filter shots logical x-ray AND laser
            analysis.union_shots(f, roi, ['simultaneous', 'laser'])
            ## filter shots logical x-ray NOT laser
            analysis.separate_shots(f, roi, ['xray', 'laser'])

            ## Sum over spatial dispersion axis to generate XES spectra for each shot laser on/off
            label1 = roi + '_simultaneous_laser'
            setattr(f, label1 + '_reduced', np.flip(np.nansum(getattr(f, label1), axis = -1), axis = 1))
            label2 = roi + '_xray_not_laser'
            setattr(f, label2 + '_reduced', np.flip(np.nansum(getattr(f, label2), axis = -1), axis = 1))

            ## Bin XES spectra laser on/off over time_bins
            label3 = label1 + '_reduced'
            self.normalized_spectrum_scatter(f, label3, 'timing_bin_indices_simultaneous_laser')
            analysis.reduce_detector_temporal(f, label3, 'timing_bin_indices_simultaneous_laser', average = False)
            self.keys_to_save.extend([label3 + '_time_binned', label3 + '_bincount',
                                      label3 + '_std', label3 + '_err', label3 + '_norm_std'])


            label4 = label2 + '_reduced'
            self.normalized_spectrum_scatter(f, label4, 'timing_bin_indices_xray_not_laser')
            analysis.reduce_detector_temporal(f, label4, 'timing_bin_indices_xray_not_laser', average = False)
            self.keys_to_save.extend([label4 + '_time_binned', label4 + '_bincount',
                                      label4 + '_std', label4 + '_err', label4 + '_norm_std'])

            ## Generate energy axis for ROI based on crystal parameters supplied in crystal dictionary
            ## If crystal dictionaries not supplied, use defined d spacing, crystal radius, and detector distance
            pixels = getattr(f, label3 + '_time_binned').shape[1]

            # crystal_dict (one dict, or one per ROI) or the crystal_* defaults; the energy
            # axis used to be skipped entirely without a crystal_dict
            d_space, radius, detector_distance = self._crystal_geometry(ii)
            analysis.make_energy_axis(f, pixels, A=detector_distance, R=radius, d=d_space, name = roi)

            self.keys_to_save.extend([roi + '_energy'])
            

        f.purge_all_keys(self.keys_to_save)

        return f

    def hit_find(self,experiment,run,verbose=False,start_index=None,end_index=None):
        """
        Per-shot total detector intensity, a hit-finding diagnostic.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is read.
        run : int
            Run number.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        start_index, end_index : int, optional
            Shot range [start_index, end_index); default to `self.start_index` and
            `self.end_index`.

        Returns
        -------
        spectroscopy_run
            With `epix` replaced by a 1D array of the per-shot image sums after
            pixels below `adu_cutoff` were zeroed, the `keys` arrays, the shot
            masks narrowed by `filters`, and `run_shots`. Nothing is purged, and
            the HDF5 handle opened by `load_run_key_delayed` is left open as `h5`.

        Notes
        -----
        Does no thresholding itself and sets no threshold anywhere. The primary
        analyses call `HitFinding.basic_detect` with a fixed cutoff (summed image
        above median - 1 std, plus a floor of 100 everywhere except
        `primary_analysis_static`), so the returned `epix` is for inspecting the
        per-shot intensity distribution that cutoff acts on. `pixels_to_patch` is
        copied onto the analysis object but no patching is applied.
        """
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        f.load_run_keys(self.keys,self.friendly_names)
        f.load_run_key_delayed(self.key_epix,self.friendly_name_epix)
        f.get_run_shot_properties()

        analysis=XESAnalysis()
        if hasattr(self, 'pixels_to_patch'):
            analysis.pixels_to_patch=self.pixels_to_patch
        analysis.filter_detector_adu(f,'epix',adu_threshold=self.adu_cutoff)
        f.epix=np.nansum(np.nansum(f.epix,axis=1),axis=1)
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold'])  
        return f
            
        
class _RIXSMixin:
    """
    Shared by the RIXS controllers: one incident-energy axis per run, so that shot
    batches of a step scan line up, and a sum-over-batches combine step.
    """
    # the incident-energy axis decides the RIXS numbers as much as the time axis does
    cache_config_extra_keys = ('energy_bins', 'minenergy', 'maxenergy', 'numpoints_energy')

    def energy_setpoints(self, experiment, run):
        """Unique mono setpoints of the whole run (honoring end_index), or None without a setpoint key."""
        if 'energy_E_setpoint' not in self.friendly_names:
            return None
        end = -1 if self.end_index in (None, -1) else self.end_index + 1
        f = spectroscopy_run(experiment, run, end_index=end)
        f.load_run_keys([self.keys[self.friendly_names.index('energy_E_setpoint')]], ['energy_E_setpoint'])
        if not hasattr(f, 'energy_E_setpoint'):
            return None
        values = np.asarray(f.energy_E_setpoint, dtype=float)
        return np.unique(values[np.isfinite(values)])

    def _prepare_runs(self, experiment, verbose=False):
        """A shot batch sees only part of an energy scan, so every batch takes the axis of its whole run."""
        self.energy_bins_by_run = {}
        if getattr(self, 'energy_bins', None) is not None:
            return
        for run in self.runs:
            bins = self.energy_setpoints(experiment, run)
            if bins is not None and bins.size:
                self.energy_bins_by_run[run] = bins
                self.update_status('Run %s: %d incident-energy setpoints from %.6g to %.6g'
                                   % (run, bins.size, bins[0], bins[-1]))

    def _batch_energy_bins(self, f, run):
        """The user's energy_bins, else the whole-run setpoints, else this batch's setpoints, else a regular grid."""
        bins = getattr(self, 'energy_bins', None)
        if bins is None:
            bins = getattr(self, 'energy_bins_by_run', {}).get(run)
        if bins is None:
            try:
                bins = np.unique(getattr(f, 'energy_E_setpoint'))
            except (KeyError, AttributeError) as e:
                self.update_status('Key does not exist: %s' % e.args[0])
                bins = np.linspace(self.minenergy, self.maxenergy, self.numpoints_energy)
        return np.asarray(bins)

    def combine_analyzed_runs(self, analysis, average_laser_off=False):
        """
        Sum the RIXS planes of all shot batches with `combine_rixs_batches`.

        Parameters
        ----------
        analysis : XESAnalysis
            Supplies `combine_rixs_batches`.
        average_laser_off : bool, optional
            Must be False; a time-averaged laser-off reference is not implemented
            for RIXS.

        Returns
        -------
        dict
            The combined arrays, which are also stored on this object:
            `<roi>_summed_laser_on` and `<roi>_summed_laser_off` with `_std`,
            `_err` and `_bincount`, plus `energy_bins`, `roi_list`, the
            `<roi>_energy` axes and `time_bins` when the batches carry one (always
            for `RIXSBatchAnalysis_2D`, only with a configured time axis for
            `RIXSBatchAnalysis_1D`).

        Raises
        ------
        ValueError
            If `average_laser_off` is True, or (from `combine_rixs_batches`) if
            there are no batches or they do not share one energy and time axis.
        """
        if average_laser_off:
            raise ValueError('average_laser_off is not implemented for RIXS analysis.')
        return analysis.combine_rixs_batches(self)


class RIXSBatchAnalysis_2D(_RIXSMixin, BatchAnalysis):     
    """
    RIXS controller binned in both delay time and incident energy.

    Per ROI and laser arm, the emission spectra are summed per (time bin,
    incident-energy bin), giving arrays of shape (time bins, energy bins,
    pixels). The incident-energy axis comes from `_RIXSMixin`: `energy_bins` if
    set, else the unique 'energy_E_setpoint' values of the whole run, else a
    regular grid from `minenergy`, `maxenergy` and `numpoints_energy`. A time
    axis is required (`time_bins`, or `mintime` and `maxtime` with `numpoints`
    or `time_step`). Batches are combined by summation with
    `combine_rixs_batches`.
    """
    def __init__(self, *args, **kwargs):
        """
        Set the RIXS defaults on top of the `BatchAnalysis` ones.

        Parameters
        ----------
        *args, **kwargs
            Passed to `BatchAnalysis.__init__` (`verbose`).

        Notes
        -----
        Sets `mintime`, `maxtime`, `numpoints` and `time_step` to None (a time
        axis must be supplied before analysis), `minenergy` 7.105, `maxenergy`
        7.135 and `numpoints_energy` 90 for the fallback incident-energy grid (in
        the units of the loaded 'energy' key; the defaults are keV values around
        the Fe K edge), `energy_bins` None, `energy_bins_by_run` {} (filled by
        `_prepare_runs`) and `filters` [].
        """
        super().__init__(*args, **kwargs)
        self.mintime=None
        self.maxtime=None
        self.numpoints=None
        self.time_step=None
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=90
        self.energy_bins=None
        self.energy_bins_by_run={}
        self.filters=[]

    def _prepare_runs(self, experiment, verbose=False):
        """
        Collect each run's incident-energy setpoints and build the time axis.

        Runs `_RIXSMixin._prepare_runs`, which fills `energy_bins_by_run` unless
        `energy_bins` is set, then `_resolve_time_bins`, which raises ValueError
        if no time axis was configured. Called before shot batches are dispatched
        so every batch of a run shares both axes.
        """
        _RIXSMixin._prepare_runs(self, experiment, verbose)
        self._resolve_time_bins()

    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
        """
        Time- and incident-energy-binned XES of one run or shot batch.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        start_index, end_index : int, optional
            Shot range [start_index, end_index); default to `self.start_index` and
            `self.end_index`, and are written back to those attributes.

        Returns
        -------
        spectroscopy_run
            Purged down to `self.keys_to_save`. For every ROI in `self.roi_list`
            and each arm label `<roi>_simultaneous_laser_reduced` and
            `<roi>_xray_not_laser_reduced`: `_time_energy_binned` (per-shot spectra
            summed per bin, shape (time bins, energy bins, pixels)), `_bincount`
            and `_std`; plus `time_bins`, `energy_bins`, `<roi>_energy` (eV,
            emission axis), `run_shots` and the bookkeeping keys. No `_err` or
            `_norm_std` is produced on this path.

        Notes
        -----
        Same structure as `XESBatchAnalysisRotation.primary_analysis` with an
        incident-energy axis added. When `scattering` is True the summed
        'epix10k2M/azav_azav' signal replaces `ipm`. The delay axis is binned onto
        `time_bins` and two 'delays' range filters are appended to `self.filters`
        on every call; the 'energy' key is binned onto `_batch_energy_bins(f, run)`
        with `XASAnalysis.energy_binning`; both `timing_bin_indices` and
        `energy_bin_indices` are split by arm; the detector is loaded by droplet
        reconstruction or from `key_epix` with `import_roi` and cut into `rois`;
        optional hit finding cuts `epix`, the shot masks and the friendly-name keys
        (not the ROI arrays or the bin indices). Per ROI: ADU zeroing, pixel
        patching, rotation by `angle`, arm selection, sum over the last image axis
        with a flip of the pixel axis, `reduce_detector_2D(average=False)`, and the
        energy axis from `_crystal_geometry`. `self.keys_to_save` is extended in
        place.
        """
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0

        self.end_index=end_index
        self.start_index=start_index
        
        self._resolve_time_bins()

        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        analysis=XESAnalysis()

        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]

        if hasattr(self, 'pixels_to_patch'):
            analysis.pixels_to_patch=self.pixels_to_patch

        analysis.time_binning(f, self.time_bins)
        self.keys_to_save.extend(['time_bins'])
        self._add_generated_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self._add_generated_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

        # Incident-energy axis shared by every batch of the run (see _RIXSMixin).
        # energy_binning lives on XASAnalysis; the rest of the RIXS pass uses XESAnalysis.
        XASAnalysis().energy_binning(f, self._batch_energy_bins(f, run), 'energy')
        self.keys_to_save.extend(['energy_bins'])

        for fil in self.filters:
            analysis.filter_shots(f, fil['FilterType'], fil['FilterKey'], fil['FilterThreshold'])
    
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])
        analysis.union_shots(f,'energy_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'energy_bin_indices',['xray','laser'])

        if self.use_droplets:
            analysis.droplet_reconstruction(f, self.key_epix, self.friendly_name_epix, rois = self.rois, shot_range = [self.start_index, self.end_index])
        else:
            f.load_run_key_delayed(self.key_epix,self.friendly_name_epix,rois=self.import_roi,combine = self.combine_rois)
            analysis.apply_roi(f, self.friendly_name_epix[0], rois = self.rois, combine = self.combine_rois)

        self.roi_list = [attr for attr in dir(f) if 'epix_ROI' in attr]
        self.keys_to_save.extend(['roi_list'])

        if self.hitfind:
            from XSpect.XSpect_Processor import HitFinding
            f.update_status(f'Starting hit finding')
            hits,mean_sum,std_sum,threshold,sum_images=HitFinding.basic_detect(f.epix,cutoff_multiplier=1,absolute_threshold=100)
            f.update_status(f'Hit finding on epix. Hits found: {str(len(hits))}, median intensity: {str(mean_sum)}, std: {std_sum}, threshold: {threshold}')
            f.epix=f.epix[hits]
            f.xray=f.xray[hits]
            f.laser=f.laser[hits]
            f.simultaneous=np.logical_and(f.xray,f.laser)
            f.update_status(f'Applying Hits to ePix detector. New size {str(np.shape(f.epix)[0])}')
            for name in self.friendly_names:
                setattr(f, name,getattr(f,name)[hits])
            f.run_shots['XES_Hits']=len(hits)
            f.sum_images=sum_images


        for ii, roi in enumerate(self.roi_list):
            if not self.use_droplets:
                analysis.filter_detector_adu(f,roi,adu_threshold=self.adu_cutoff)

            if hasattr(self, 'pixels_to_patch'):
                analysis.patch_pixels(f,roi,axis=1)
            
            if isinstance(self.angle, list) and (len(self.angle) == len(self.roi_list)):
                if self.angle[ii] !=0:
                    start = time.time()
                    setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[ii], axes = [1,2]))
                    end = time.time()
                    f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[ii], end - start))
            elif isinstance(self.angle, list) and not (len(self.angle) == len(self.roi_list)):
                f.update_status('Length of provided list of angles does not match length of provided ROIs, will apply first angle to all ROIs...')
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[0], axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[0], end - start))
            elif self.angle != 0 and not isinstance(self.angle, list):
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle, axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle, end - start))

            analysis.union_shots(f, roi, ['simultaneous', 'laser'])
            analysis.separate_shots(f, roi, ['xray', 'laser'])
        
            label1 = roi + '_simultaneous_laser'
            setattr(f, label1 + '_reduced', np.flip(np.nansum(getattr(f, label1), axis = -1), axis = 1))
            label2 = roi + '_xray_not_laser'
            setattr(f, label2 + '_reduced', np.flip(np.nansum(getattr(f, label2), axis = -1), axis = 1))
        
            label3 = label1 + '_reduced'
            # analysis.reduce_detector_temporal(f, label3, 'timing_bin_indices_simultaneous_laser', average = False)
            analysis.reduce_detector_2D(f, label3, 'time_bins', 'timing_bin_indices_simultaneous_laser', 'energy_bins', 'energy_bin_indices_simultaneous_laser', average = False)
            self.keys_to_save.extend([label3 + '_time_energy_binned', label3 + '_bincount', label3 + '_std'])
            
            label4 = label2 + '_reduced'
            analysis.reduce_detector_2D(f, label4, 'time_bins', 'timing_bin_indices_xray_not_laser', 'energy_bins', 'energy_bin_indices_xray_not_laser', average = False)
            self.keys_to_save.extend([label4 + '_time_energy_binned', label4 + '_bincount', label4 + '_std'])

            # (time, energy, pixel): the emission axis is the last one
            pixels = getattr(f, label3 + '_time_energy_binned').shape[2]

            # crystal_dict (one dict, or one per ROI) or the crystal_* defaults; the energy
            # axis used to be skipped entirely without a crystal_dict
            d_space, radius, detector_distance = self._crystal_geometry(ii)
            analysis.make_energy_axis(f, pixels, A=detector_distance, R=radius, d=d_space, name = roi)

            self.keys_to_save.extend([roi + '_energy'])
            

        f.purge_all_keys(self.keys_to_save)

        return f
        
class RIXSBatchAnalysis_1D(_RIXSMixin, BatchAnalysis):     
    """
    RIXS controller binned in incident energy, with an optional time axis.

    Per ROI and laser arm, the emission spectra are summed per incident-energy
    bin, giving (energy bins, pixels) planes. The incident-energy axis comes
    from `_RIXSMixin` (`energy_bins`, else the whole run's 'energy_E_setpoint'
    values, else a regular grid). Delays are binned and range-filtered only
    when a time axis was configured through `time_bins`, `numpoints` or
    `time_step`; the time axis is not used for the reduction. Batches are
    combined by summation with `combine_rixs_batches`.
    """
    def __init__(self, *args, **kwargs):
        """
        Set the RIXS defaults on top of the `BatchAnalysis` ones.

        Parameters
        ----------
        *args, **kwargs
            Passed to `BatchAnalysis.__init__` (`verbose`).

        Notes
        -----
        Sets `mintime`, `maxtime`, `numpoints` and `time_step` to None (a time
        axis is optional for this controller), `minenergy` 7.105, `maxenergy`
        7.135 and `numpoints_energy` 90 for the fallback incident-energy grid (in
        the units of the loaded 'energy' key; the defaults are keV values around
        the Fe K edge), `energy_bins` None, `energy_bins_by_run` {} (filled by
        `_prepare_runs`) and `filters` [].
        """
        super().__init__(*args, **kwargs)
        self.mintime=None
        self.maxtime=None
        self.numpoints=None
        self.time_step=None
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=90
        self.energy_bins=None
        self.energy_bins_by_run={}
        self.filters=[]

    def _prepare_runs(self, experiment, verbose=False):
        """
        Collect each run's incident-energy setpoints; build the time axis if asked.

        Runs `_RIXSMixin._prepare_runs`, then `_resolve_time_bins` only when
        `time_bins`, `numpoints` or `time_step` is set, so a RIXS plane without
        time resolution needs no delay axis.
        """
        _RIXSMixin._prepare_runs(self, experiment, verbose)
        if self.time_bins is not None or self.numpoints is not None or self.time_step is not None:
            self._resolve_time_bins()

    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
        """
        Incident-energy-binned XES of one run or shot batch.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).
        start_index, end_index : int, optional
            Shot range [start_index, end_index); default to `self.start_index` and
            `self.end_index`, and are written back to those attributes.

        Returns
        -------
        spectroscopy_run
            Purged down to `self.keys_to_save`. For every ROI in `self.roi_list`
            and each arm label `<roi>_simultaneous_laser_reduced` and
            `<roi>_xray_not_laser_reduced`: `_energy_binned` (per-shot spectra
            summed per incident-energy bin, shape (energy bins, pixels)),
            `_bincount` and `_std`; plus `energy_bins`, `<roi>_energy` (eV,
            emission axis), `time_bins` when a time axis was configured,
            `run_shots` and the bookkeeping keys.

        Notes
        -----
        As `RIXSBatchAnalysis_2D.primary_analysis`, except that delay binning and
        the two appended 'delays' filters happen only when `time_bins`,
        `numpoints` or `time_step` is set, only `energy_bin_indices` is split by
        arm, and each ROI is reduced with `reduce_detector_1D(average=False)` over
        `energy_bins`. When `scattering` is True the summed 'epix10k2M/azav_azav'
        signal replaces `ipm`. Hit finding, ADU zeroing, pixel patching, rotation
        and the flip of the pixel axis are applied as in the 2D controller.
        `self.keys_to_save` is extended in place.
        """
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0

        self.end_index=end_index
        self.start_index=start_index
        
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        analysis=XESAnalysis()

        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]

        if hasattr(self, 'pixels_to_patch'):
            analysis.pixels_to_patch=self.pixels_to_patch

        # A RIXS plane without time resolution needs no delay axis; bin and filter in
        # time only when the user asked for one.
        if self.time_bins is not None or self.numpoints is not None or self.time_step is not None:
            analysis.time_binning(f, self._resolve_time_bins())
            self.keys_to_save.extend(['time_bins'])
            self._add_generated_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
            self._add_generated_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

        # Incident-energy axis shared by every batch of the run (see _RIXSMixin).
        # energy_binning lives on XASAnalysis; the rest of the RIXS pass uses XESAnalysis.
        XASAnalysis().energy_binning(f, self._batch_energy_bins(f, run), 'energy')
        self.keys_to_save.extend(['energy_bins'])

        for fil in self.filters:
            analysis.filter_shots(f, fil['FilterType'], fil['FilterKey'], fil['FilterThreshold'])

        analysis.union_shots(f,'energy_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'energy_bin_indices',['xray','laser'])

        if self.use_droplets:
            analysis.droplet_reconstruction(f, self.key_epix, self.friendly_name_epix, rois = self.rois, shot_range = [self.start_index, self.end_index])
        else:
            f.load_run_key_delayed(self.key_epix,self.friendly_name_epix,rois=self.import_roi,combine = self.combine_rois)
            analysis.apply_roi(f, self.friendly_name_epix[0], rois = self.rois, combine = self.combine_rois)

        self.roi_list = [attr for attr in dir(f) if 'epix_ROI' in attr]
        self.keys_to_save.extend(['roi_list'])

        if self.hitfind:
            from XSpect.XSpect_Processor import HitFinding
            f.update_status(f'Starting hit finding')
            hits,mean_sum,std_sum,threshold,sum_images=HitFinding.basic_detect(f.epix,cutoff_multiplier=1,absolute_threshold=100)
            f.update_status(f'Hit finding on epix. Hits found: {str(len(hits))}, median intensity: {str(mean_sum)}, std: {std_sum}, threshold: {threshold}')
            f.epix=f.epix[hits]
            f.xray=f.xray[hits]
            f.laser=f.laser[hits]
            f.simultaneous=np.logical_and(f.xray,f.laser)
            f.update_status(f'Applying Hits to ePix detector. New size {str(np.shape(f.epix)[0])}')
            for name in self.friendly_names:
                setattr(f, name,getattr(f,name)[hits])
            f.run_shots['XES_Hits']=len(hits)
            f.sum_images=sum_images


        for ii, roi in enumerate(self.roi_list):
            if not self.use_droplets:
                analysis.filter_detector_adu(f,roi,adu_threshold=self.adu_cutoff)

            if hasattr(self, 'pixels_to_patch'):
                analysis.patch_pixels(f,roi,axis=1)
            
            if isinstance(self.angle, list) and (len(self.angle) == len(self.roi_list)):
                if self.angle[ii] !=0:
                    start = time.time()
                    setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[ii], axes = [1,2]))
                    end = time.time()
                    f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[ii], end - start))
            elif isinstance(self.angle, list) and not (len(self.angle) == len(self.roi_list)):
                f.update_status('Length of provided list of angles does not match length of provided ROIs, will apply first angle to all ROIs...')
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[0], axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[0], end - start))
            elif self.angle != 0 and not isinstance(self.angle, list):
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle, axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle, end - start))

            analysis.union_shots(f, roi, ['simultaneous', 'laser'])
            analysis.separate_shots(f, roi, ['xray', 'laser'])
        
            label1 = roi + '_simultaneous_laser'
            setattr(f, label1 + '_reduced', np.flip(np.nansum(getattr(f, label1), axis = -1), axis = 1))
            label2 = roi + '_xray_not_laser'
            setattr(f, label2 + '_reduced', np.flip(np.nansum(getattr(f, label2), axis = -1), axis = 1))
        
            label3 = label1 + '_reduced'           
            analysis.reduce_detector_1D(f, label3, 'energy_bins', 'energy_bin_indices_simultaneous_laser', average = False)
            self.keys_to_save.extend([label3 + '_energy_binned', label3 + '_bincount', label3 + '_std'])
            
            label4 = label2 + '_reduced'
            analysis.reduce_detector_1D(f, label4, 'energy_bins', 'energy_bin_indices_xray_not_laser', average = False)
            self.keys_to_save.extend([label4 + '_energy_binned', label4 + '_bincount', label4 + '_std'])

            pixels = getattr(f, label3 + '_energy_binned').shape[1]

            # crystal_dict (one dict, or one per ROI) or the crystal_* defaults; the energy
            # axis used to be skipped entirely without a crystal_dict
            d_space, radius, detector_distance = self._crystal_geometry(ii)
            analysis.make_energy_axis(f, pixels, A=detector_distance, R=radius, d=d_space, name = roi)

            self.keys_to_save.extend([roi + '_energy'])
            

        f.purge_all_keys(self.keys_to_save)

        return f
    

class XASBatchAnalysis(BatchAnalysis):
    """
    Time- and incident-energy-resolved XAS controller for 1D signals.

    Works on per-shot scalar keys rather than detector images: the detector
    signal under the friendly name 'epix' (for example an ROI sum) and the I0
    channel under 'ipm' (replaced by the summed epix10k2M azimuthal average
    when `scattering` is True). `primary_analysis` sums both per (time bin,
    incident-energy bin) and laser arm for a whole run;
    `primary_analysis_static` sums per incident-energy bin only. The energy
    axis is `energy_bins` if set, else the unique 'energy_E_setpoint' values of
    the first run analyzed, else a grid from `minenergy`, `maxenergy` and
    `numpoints_energy`. This is the controller gui.py drives.
    """
    def __init__(self, *args, **kwargs):
        """
        Set the XAS defaults on top of the `BatchAnalysis` ones.

        Parameters
        ----------
        *args, **kwargs
            Passed to `BatchAnalysis.__init__` (`verbose`).

        Notes
        -----
        Sets `mintime`, `maxtime`, `numpoints` and `time_step` to None (a time
        axis must be supplied before `primary_analysis`), `minenergy` 7.105,
        `maxenergy` 7.135 and `numpoints_energy` 90 for the fallback
        incident-energy grid (in the units of the loaded 'energy' key; the defaults
        are keV values around the Fe K edge), and `filters` []. `energy_bins` is
        not set; the primary analyses create it from the first run when the user
        has not.
        """
        super().__init__(*args, **kwargs)
        self.mintime=None
        self.maxtime=None
        self.numpoints=None
        self.time_step=None
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=90
        self.filters=[]

    def _prepare_runs(self, experiment, verbose=False):
        """
        Build the time axis and the shared energy axis before runs go to a Pool.

        The energy axis comes from the first run's setpoints when energy_bins is
        not set, as in the serial loop, so every worker bins onto one grid. Static
        dispatch (primary_analysis_static) skips the time axis.
        """
        if not self._static_dispatch():
            self._resolve_time_bins()
        self._prepare_energy_axis(experiment)

    def primary_analysis_loop(self, experiment, verbose=False):
        """
        Run `primary_analysis` on every run in `self.runs`, one after another.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run files are analyzed.
        verbose : bool, optional
            Passed to `primary_analysis` (default False).

        Notes
        -----
        Same behavior as `BatchAnalysis.primary_analysis_loop`: whole runs,
        results in `self.analyzed_runs` in `self.runs` order, no `_prepare_runs`,
        no combine. Because `primary_analysis` stores the first run's energy axis
        on `self.energy_bins`, the later runs in the loop are binned onto that
        axis.
        """
        self.update_status(f"Starting primary analysis loop with experiment={experiment}, verbose={verbose}.")
        analyzed_runs = []
        for run in self.runs:
            analyzed_runs.append(self.primary_analysis(experiment, run, verbose))
        self.analyzed_runs = analyzed_runs
        self.update_status("Primary analysis loop completed.")
    def primary_analysis_parallel_loop(self, cores, experiment, verbose=False):
        """
        Run `primary_analysis` on each run in its own worker process.

        Parameters
        ----------
        cores : int
            Worker processes in the Pool.
        experiment : spectroscopy_experiment
            Experiment whose run files are analyzed.
        verbose : bool, optional
            Passed to `primary_analysis` (default False).

        Notes
        -----
        Same behavior as `BatchAnalysis.primary_analysis_parallel_loop`:
        `_prepare_runs` builds the time axis first, the runs go through
        `Pool.imap` via `_primary_analysis_for_run`, the results are sorted by
        (run_number, end_index) into `self.analyzed_runs`, and the `energy_bins` a
        worker derived for the first run is copied onto this object when
        `self.energy_bins` is unset. Each worker without `energy_bins` derives its
        own axis from its run's setpoints. No timeout, caching or combine step.
        """
        self.update_status(f"Starting parallel analysis loop with cores={cores}, experiment={experiment}, verbose={verbose}.")
        # Axes derived inside the workers never reach this object, so build them here first
        self._prepare_runs(experiment, verbose)
        pool = Pool(processes=cores)
        analyzed_runs = []

        with tqdm(total=len(self.runs), desc="Processing Runs", unit="Run") as pbar:
            # imap supplies the run positionally; primary_analysis takes (experiment, run)
            for analyzed_run in pool.imap(partial(self._primary_analysis_for_run, experiment=experiment, verbose=verbose), self.runs):
                pbar.update(1)
                analyzed_runs.append(analyzed_run)

        pool.close()
        pool.join()

        analyzed_runs = [analyzed_run for analyzed_run in sorted(analyzed_runs, key=lambda x: (x.run_number, x.end_index))]
        self.analyzed_runs = analyzed_runs
        # the energy axis a worker derived from the first run's setpoints stays on that run
        if getattr(self, 'energy_bins', None) is None and analyzed_runs and getattr(analyzed_runs[0], 'energy_bins', None) is not None:
            self.energy_bins = analyzed_runs[0].energy_bins
        # every run must have been binned onto one energy grid (see _prepare_energy_axis)
        axes = [getattr(r, 'energy_bins', None) for r in analyzed_runs]
        if any(a is not None for a in axes):
            first = axes[0]
            for r, a in zip(analyzed_runs[1:], axes[1:]):
                if a is None or first is None or np.shape(a) != np.shape(first) or not np.array_equal(a, first):
                    raise ValueError('Run %s was binned onto a different energy axis than run %s; set '
                                     'energy_bins on the controller so that every run shares one grid.'
                                     % (r.run_number, analyzed_runs[0].run_number))
        self.update_status("Parallel analysis loop completed.")
    def primary_analysis(self,experiment,run,verbose=False):
        """
        Time- and energy-binned signal and I0 sums for one whole run.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number; the whole run is read.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).

        Returns
        -------
        spectroscopy_run
            With `epix_simultaneous_laser_time_energy_binned`,
            `epix_xray_not_laser_time_energy_binned`,
            `ipm_simultaneous_laser_time_energy_binned` and
            `ipm_xray_not_laser_time_energy_binned`, each of shape (time bins,
            energy bins) with `_bincount` and `_std` companions, plus `time_bins`,
            `energy_bins`, `delays`, the loaded keys and the arm-split copies of
            `epix`, `ipm`, `energy` and the bin indices. Nothing is purged.

        Notes
        -----
        Loads `keys`; when `scattering` is True the summed 'epix10k2M/azav_azav'
        signal replaces `ipm`. Resolves `time_bins`. The energy axis is
        `self.energy_bins` if that attribute exists, else the unique
        'energy_E_setpoint' values of this run, else linspace(minenergy,
        maxenergy, numpoints_energy); a derived axis is stored on
        `self.energy_bins`, so the first run analyzed fixes it for the rest. Bins
        the delay axis (picoseconds), appends two 'delays' range filters to
        `self.filters` on every call, bins 'energy' onto `energy_bins` with the
        bins as centers, applies `filters`, splits by laser arm and reduces with
        `reduce_detector_2D`. The arrays are sums per bin: `average=True` is
        passed, but `reduce_detector_2D` does not apply it.
        """
        f=spectroscopy_run(experiment,run,verbose=verbose)
        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)
        
        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
            
        analysis=XASAnalysis()
        
        self._resolve_time_bins()
                
        try:
            elist = self.energy_bins
        except:
            self.update_status('elist not provided')
            try:
                energy_val = getattr(f, 'energy_E_setpoint')
                elist = np.unique(energy_val)
                setattr(self, 'energy_bins', elist)
            except (KeyError, AttributeError) as e:
                self.update_status('Key does not exist: %s' % e.args[0])
                elist = np.linspace(self.minenergy,self.maxenergy,self.numpoints_energy)
                setattr(self, 'energy_bins', elist)

        analysis.time_binning(f,self.time_bins)
        self._add_generated_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self._add_generated_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

        analysis.energy_binning(f,self.energy_bins,'energy')
        
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold']) 
            
        analysis.union_shots(f,'epix',['simultaneous','laser'])
        analysis.separate_shots(f,'epix',['xray','laser'])
        analysis.union_shots(f,'ipm',['simultaneous','laser'])
        analysis.separate_shots(f,'ipm',['xray','laser'])
        analysis.union_shots(f,'energy',['simultaneous','laser'])
        analysis.separate_shots(f,'energy',['xray','laser'])
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])
        analysis.union_shots(f,'energy_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'energy_bin_indices',['xray','laser'])
        
        analysis.reduce_detector_2D(f, 'epix_simultaneous_laser', 'time_bins', 'timing_bin_indices_simultaneous_laser', 'energy_bins', 'energy_bin_indices_simultaneous_laser', average=True)
        analysis.reduce_detector_2D(f, 'epix_xray_not_laser', 'time_bins', 'timing_bin_indices_xray_not_laser', 'energy_bins', 'energy_bin_indices_xray_not_laser', average=True)
        analysis.reduce_detector_2D(f, 'ipm_simultaneous_laser', 'time_bins', 'timing_bin_indices_simultaneous_laser', 'energy_bins', 'energy_bin_indices_simultaneous_laser', average=True)
        analysis.reduce_detector_2D(f, 'ipm_xray_not_laser', 'time_bins', 'timing_bin_indices_xray_not_laser', 'energy_bins', 'energy_bin_indices_xray_not_laser', average=True)
        return f

    def primary_analysis_static(self,experiment,run,verbose=False):
        """
        Energy-binned signal and I0 sums for one whole run, no time axis.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number; the whole run is read.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).

        Returns
        -------
        spectroscopy_run
            With `epix_simultaneous_laser_energy_binned`,
            `epix_xray_not_laser_energy_binned`,
            `ipm_simultaneous_laser_energy_binned` and
            `ipm_xray_not_laser_energy_binned` (sums per incident-energy bin, one
            value per bin) with `_bincount` and `_std`, plus `energy_bins`, the
            loaded keys and the arm-split copies. Nothing is purged. These are the
            key names `XASBatchAnalysis_1D_energy.primary_analysis` produces.

        Notes
        -----
        The energy axis is `self.energy_bins` if set, else the unique
        'energy_E_setpoint' values of this run, else linspace(minenergy,
        maxenergy, numpoints_energy); whichever is used is stored on
        `self.energy_bins`. When `scattering` is True the summed
        'epix10k2M/azav_azav' signal replaces `ipm`. Applies `filters`, bins
        'energy' with the bins as centers, splits the bin indices and then `epix`
        and `ipm` by laser arm, and reduces each with
        `reduce_detector_1D(average=False)`. No delay filters are added.
        """
        f=spectroscopy_run(experiment,run,verbose=verbose)
        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)
        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
        analysis=XASAnalysis()
        # the user's energy_bins, else the unique mono setpoints, else a regular grid
        elist = getattr(self, 'energy_bins', None)
        if elist is None:
            try:
                elist = np.unique(getattr(f, 'energy_E_setpoint'))
            except (KeyError, AttributeError) as e:
                self.update_status('Key does not exist: %s' % e.args[0])
                elist = np.linspace(self.minenergy,self.maxenergy,self.numpoints_energy)
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold']) 
        #analysis.union_shots(f,'epix',['simultaneous','laser'])
        #analysis.separate_shots(f,'epix',['xray','laser'])
        #analysis.union_shots(f,'ipm',['simultaneous','laser'])
        #analysis.separate_shots(f,'ipm',['xray','laser'])
        #analysis.union_shots(f,'energy',['simultaneous','laser'])
        #analysis.separate_shots(f,'energy',['xray','laser'])
        #self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
        #analysis.time_binning(f,self.time_bins)
        # energy_binning takes the bin edges themselves and centers them, as in primary_analysis
        analysis.energy_binning(f,elist,'energy')
        #analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        #analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])
        analysis.union_shots(f,'energy_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'energy_bin_indices',['xray','laser'])
        # Static spectra: signal and I0 summed per incident-energy bin for each laser arm,
        # under the same key names XASBatchAnalysis_1D_energy produces
        setattr(self, 'energy_bins', elist)
        for key in ('epix', 'ipm'):
            analysis.union_shots(f, key, ['simultaneous', 'laser'])
            analysis.separate_shots(f, key, ['xray', 'laser'])
            analysis.reduce_detector_1D(f, key + '_simultaneous_laser', 'energy_bins', 'energy_bin_indices_simultaneous_laser', average=False)
            analysis.reduce_detector_1D(f, key + '_xray_not_laser', 'energy_bins', 'energy_bin_indices_xray_not_laser', average=False)
        return f

class XASBatchAnalysis_1D_energy(BatchAnalysis):
    """
    Static XAS controller: signal and I0 summed per incident-energy bin.

    Whole-run analysis of the scalar 'epix' and 'ipm' keys with no time axis.
    The energy axis is `energy_bins` if set, else the unique
    'energy_E_setpoint' values of the first run analyzed, else a grid from
    `minenergy`, `maxenergy` and `numpoints_energy`. Produces the same keys as
    `XASBatchAnalysis.primary_analysis_static`.
    """
    def __init__(self, *args, **kwargs):
        """
        Set the energy-grid defaults on top of the `BatchAnalysis` ones.

        Parameters
        ----------
        *args, **kwargs
            Passed to `BatchAnalysis.__init__` (`verbose`).

        Notes
        -----
        Sets `minenergy` 7.105, `maxenergy` 7.135 and `numpoints_energy` 100 for
        the fallback incident-energy grid (in the units of the loaded 'energy' key;
        the defaults are keV values around the Fe K edge), and `filters` []. No
        time attributes are changed and `energy_bins` is left unset.
        """
        super().__init__(*args, **kwargs)
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=100
        self.filters=[]

    def _prepare_runs(self, experiment, verbose=False):
        """Derive the shared energy axis from the first run before runs go to a Pool."""
        self._prepare_energy_axis(experiment)

    def primary_analysis(self,experiment,run,verbose=False):
        """
        Energy-binned signal and I0 sums for one whole run.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number; the whole run is read.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).

        Returns
        -------
        spectroscopy_run
            With `epix_simultaneous_laser_energy_binned`,
            `epix_xray_not_laser_energy_binned`,
            `ipm_simultaneous_laser_energy_binned` and
            `ipm_xray_not_laser_energy_binned` (sums per incident-energy bin) with
            `_bincount` and `_std`, plus `energy_bins`, `energy_bin_indices`, the
            loaded keys and the arm-split copies of `epix`, `ipm` and `energy`.
            Nothing is purged.

        Notes
        -----
        Loads `keys`; when `scattering` is True the summed 'epix10k2M/azav_azav'
        signal replaces `ipm`. The energy axis is `self.energy_bins` if that
        attribute exists, else the unique 'energy_E_setpoint' values of this run,
        else linspace(minenergy, maxenergy, numpoints_energy); a derived axis is
        stored on `self.energy_bins`, so the first run fixes it for later runs.
        Bins 'energy' with the bins as centers, applies `filters`, splits by laser
        arm and reduces with `reduce_detector_1D(average=False)`.
        """
        f=spectroscopy_run(experiment,run,verbose=verbose)
        f.get_run_shot_properties()
        
        f.load_run_keys(self.keys,self.friendly_names)
        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
            
        analysis=XASAnalysis()
        try:
            elist = self.energy_bins
        except:
            self.update_status('elist not provided')
            try:
                energy_val = getattr(f, 'energy_E_setpoint')
                elist = np.unique(energy_val)
                setattr(self, 'energy_bins', elist)
            except (KeyError, AttributeError) as e:
                self.update_status('Key does not exist: %s' % e.args[0])
                elist = np.linspace(self.minenergy,self.maxenergy,self.numpoints_energy)
                setattr(self, 'energy_bins', elist)

        ## generate bin indices for energy
        analysis.energy_binning(f,self.energy_bins,'energy')  

        ## add filters from those defined in jupyter notebook
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold']) 
            
        ## filter shots laser on/off for detector, ipm, and energy
        analysis.union_shots(f,'epix',['simultaneous','laser'])
        analysis.separate_shots(f,'epix',['xray','laser'])
        analysis.union_shots(f,'ipm',['simultaneous','laser'])
        analysis.separate_shots(f,'ipm',['xray','laser'])
        analysis.union_shots(f,'energy',['simultaneous','laser'])
        analysis.separate_shots(f,'energy',['xray','laser'])
        analysis.union_shots(f,'energy_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'energy_bin_indices',['xray','laser'])
        
        ## bin data along energy axis for epix and ipm laser on/off 
        analysis.reduce_detector_1D(f, 'epix_simultaneous_laser', 'energy_bins', 'energy_bin_indices_simultaneous_laser', average = False)
        analysis.reduce_detector_1D(f,'epix_xray_not_laser','energy_bins', 'energy_bin_indices_xray_not_laser', average=False)
        analysis.reduce_detector_1D(f, 'ipm_simultaneous_laser', 'energy_bins', 'energy_bin_indices_simultaneous_laser', average = False)
        analysis.reduce_detector_1D(f,'ipm_xray_not_laser', 'energy_bins', 'energy_bin_indices_xray_not_laser', average=False)
        return f

class XASBatchAnalysis_1D_time(BatchAnalysis):
    """
    Time-resolved XAS controller at fixed incident energy.

    Whole-run analysis of the scalar 'epix' and 'ipm' keys summed per delay
    bin and laser arm, giving kinetics traces. The time axis is the
    `time_bins` attribute, built at construction from the defaults -2 to 10 ps
    in 240 points; assign `time_bins` directly to change it, since
    `primary_analysis` does not rebuild it from `mintime`, `maxtime` and
    `numpoints`.
    """
    def __init__(self, *args, **kwargs):
        """
        Set the time-axis defaults on top of the `BatchAnalysis` ones.

        Parameters
        ----------
        *args, **kwargs
            Passed to `BatchAnalysis.__init__` (`verbose`).

        Notes
        -----
        Sets `mintime` -2.0 and `maxtime` 10.0 (picoseconds), `numpoints` 240 and
        `time_bins` = linspace(mintime, maxtime, numpoints) evaluated here, so
        later changes to the three scalars do not move the axis unless `time_bins`
        is reassigned. Also sets `minenergy` 7.105, `maxenergy` 7.135 and
        `numpoints_energy` 90, which this controller's `primary_analysis` does not
        read, and `filters` [].
        """
        super().__init__(*args, **kwargs)
        self.mintime=-2.0
        self.maxtime=10.0
        self.numpoints=240
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=90
        self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
        self.filters=[]
    def primary_analysis(self,experiment,run,verbose=False):
        """
        Time-binned signal and I0 sums for one whole run.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number; the whole run is read.
        verbose : bool, optional
            Passed to `spectroscopy_run` (default False).

        Returns
        -------
        spectroscopy_run
            With `epix_simultaneous_laser_time_binned`,
            `epix_xray_not_laser_time_binned`, `ipm_simultaneous_laser_time_binned`
            and `ipm_xray_not_laser_time_binned` (sums per delay bin, one value per
            entry of `time_bins`) with `_bincount` and `_std`, plus `time_bins`,
            `time_bins_centered`, `delays`, `timing_bin_indices`, the loaded keys
            and the arm-split copies. Nothing is purged.

        Notes
        -----
        Loads `keys`; when `scattering` is True the summed 'epix10k2M/azav_azav'
        signal replaces `ipm`. Builds the delay axis in picoseconds from
        'lxt_ttc', 'encoder' and 'time_tool_correction' and bins it onto
        `self.time_bins` (used as is; `_resolve_time_bins` is not called), appends
        two 'delays' range filters to `self.filters` on every call, applies
        `filters`, splits `epix`, `ipm` and `timing_bin_indices` by laser arm and
        reduces with `reduce_detector_1D(average=False)`.
        """
        f=spectroscopy_run(experiment,run,verbose=verbose)
        analysis=XASAnalysis()
        
        f.get_run_shot_properties()    
        f.load_run_keys(self.keys,self.friendly_names)
        
        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]

        ## generate bin indices for time
        analysis.time_binning(f,self.time_bins)
        self._add_generated_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self._add_generated_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

        ## add filters from those defined in jupyter notebook
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold']) 

        ## filter shots laser on/off for detector, ipm, and energy
        analysis.union_shots(f,'epix',['simultaneous','laser'])
        analysis.separate_shots(f,'epix',['xray','laser'])
        analysis.union_shots(f,'ipm',['simultaneous','laser'])
        analysis.separate_shots(f,'ipm',['xray','laser'])
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])

        ## bin data along time axis for epix and ipm laser on/off 
        analysis.reduce_detector_1D(f, 'epix_simultaneous_laser', 'time_bins', 'timing_bin_indices_simultaneous_laser', average = False)
        analysis.reduce_detector_1D(f,'epix_xray_not_laser','time_bins', 'timing_bin_indices_xray_not_laser', average=False)
        analysis.reduce_detector_1D(f, 'ipm_simultaneous_laser', 'time_bins', 'timing_bin_indices_simultaneous_laser', average = False)
        analysis.reduce_detector_1D(f,'ipm_xray_not_laser', 'time_bins', 'timing_bin_indices_xray_not_laser', average=False)
        return f

class ScanAnalysis_1D(BatchAnalysis):
    """
    Scan controller: scalar signal and I0 summed per motor position.

    Whole-run analysis for step scans recorded with a 'scan' group in the
    smalldata file. The per-shot scan variable is read from 'scan/var0', its
    unique finite values become `scanvar_bins`, and the scalar 'epix' and
    'ipm' keys are summed per setpoint and laser arm. The raw I0 is kept as
    `ipm_raw` so filters can be added on it even when `scattering` replaces
    `ipm`.
    """
    def __init__(self, *args, **kwargs):
        """
        Initialize with the `BatchAnalysis` defaults.

        Parameters
        ----------
        *args, **kwargs
            Passed to `BatchAnalysis.__init__` (`verbose`). No further attributes
            are set here.
        """
        super().__init__(*args, **kwargs)
        pass
    def primary_analysis(self,experiment,run,verbose=False):
        """
        Scan-variable-binned signal and I0 sums for one whole run.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run file is analyzed.
        run : int
            Run number; the whole run is read.
        verbose : bool, optional
            Accepted but not used: the run object is created with verbose=True, so
            its status messages are always printed.

        Returns
        -------
        spectroscopy_run
            With `epix_simultaneous_laser_scanvar_binned`,
            `epix_xray_not_laser_scanvar_binned`,
            `ipm_simultaneous_laser_scanvar_binned` and
            `ipm_xray_not_laser_scanvar_binned` (sums per setpoint) with
            `_bincount` and `_std`, plus `scan` (per-shot motor readback),
            `scanvar_bins`, `scanvar_indices`, `motorname`, `ipm_raw`, the loaded
            keys and the arm-split copies. Nothing is purged.

        Raises
        ------
        ValueError
            If `scattering` is True and the scattering signal has a different
            number of shots than the run.
        AttributeError
            From `bin_uniques`, when the run file has no readable 'scan/var0'
            (see Notes).

        Notes
        -----
        Copies `ipm` to `ipm_raw` before, when `scattering` is True, replacing
        `ipm` with the summed 'epix10k2M/azav_azav' signal. Applies `filters`,
        then reads 'scan/var0' into `scan` and the other names in the 'scan' group
        (except 'varStep') into `motorname`. Any error in that read, including a
        file with no 'scan' group, is swallowed by a bare except, so `scan` is
        never set and the following `bin_uniques(f, 'scan')` raises
        AttributeError. `bin_uniques` sets `scanvar_bins` to the unique finite
        scan values, used as bin centers, after which `epix`, `ipm` and
        `scanvar_indices` are split by laser arm and reduced with
        `reduce_detector_1D(average=False)`.
        """
        f=spectroscopy_run(experiment,run=run,verbose=True)
        analysis=XASAnalysis()
        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        # Keep the raw ipm channel under its own key. 'ipm' is the normalization
        # channel and may be replaced by the scattering signal below, so shot
        # filters should be added on 'ipm_raw' to act on the real ipm values.
        if hasattr(f, 'ipm'):
            f.ipm_raw = np.array(f.ipm)

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            if f.scattering.shape[0] != f.total_shots:
                raise ValueError('Scattering normalization has %d shots but the run has %d shots. load_sum_run_scattering ignores start_index/end_index.' % (f.scattering.shape[0], f.total_shots))
            f.ipm=f.scattering[:]
            f.update_status('Normalization channel (ipm) taken from scattering: epix10k2M/azav_azav. Raw ipm retained as ipm_raw.')
        else:
            f.update_status('Normalization channel (ipm) taken from the loaded ipm key. Also available as ipm_raw.')

        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold'])

        with h5py.File(f.run_file, 'r') as fh:
            try:
                scanlist = list(fh['scan'].keys())
                setattr(f, 'scan', fh['scan/var0'][:])
                motorname = [item for item in scanlist if 'var0' not in item]
                motorname = [item for item in motorname if 'varStep' not in item]
                setattr(f, 'motorname', motorname)
            except:
                pass
                
        ## Generate scanvar_bins from unique values of scan key in h5
        analysis.bin_uniques(f,'scan')
        
        ## Filter laser on/off for epix, ipm, and scanv
        analysis.union_shots(f,'epix',['simultaneous','laser'])
        analysis.separate_shots(f,'epix',['xray','laser'])
        analysis.union_shots(f,'ipm',['simultaneous','laser'])
        analysis.separate_shots(f,'ipm',['xray','laser'])
        analysis.union_shots(f,'scanvar_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'scanvar_indices',['xray','laser'])

        ## bin data along scanvar axis for epix and ipm laser on/off 
        analysis.reduce_detector_1D(f, 'epix_simultaneous_laser', 'scanvar_bins', 'scanvar_indices_simultaneous_laser', average = False)
        analysis.reduce_detector_1D(f,'epix_xray_not_laser','scanvar_bins', 'scanvar_indices_xray_not_laser', average=False)
        analysis.reduce_detector_1D(f, 'ipm_simultaneous_laser', 'scanvar_bins', 'scanvar_indices_simultaneous_laser', average = False)
        analysis.reduce_detector_1D(f,'ipm_xray_not_laser', 'scanvar_bins', 'scanvar_indices_xray_not_laser', average=False)
        return f

class ScanAnalysis_1D_XES(BatchAnalysis):
    """
    Scan-variable-resolved XES controller with shot-batch support.

    Per ROI and laser arm, the emission spectra are summed per scan setpoint,
    with the I0 ('ipm', or the summed epix10k2M azimuthal average when
    `scattering` is True) summed per setpoint alongside. Designed for
    `primary_analysis_parallel_range`: `_prepare_runs` reads each whole run's
    'scan/var0' setpoints into `scanvar_bins_by_run`, so every shot batch of a
    run is binned onto the same axis and `combine_analyzed_runs` can sum the
    batches with `combine_scanvar_batches`. Caches go to
    'XSpect_processed/scanvar_batches', and `cache_config_extra_keys` adds
    `scattering` and `filters` to the cache configuration because both change
    the binned numbers.
    """
    def __init__(self, *args, **kwargs):
        """
        Set the scan-XES defaults on top of the `BatchAnalysis` ones.

        Parameters
        ----------
        *args, **kwargs
            Passed to `BatchAnalysis.__init__` (`verbose`).

        Notes
        -----
        Sets `scattering` False, `cache_dir` to 'XSpect_processed/scanvar_batches'
        (kept apart from the time-resolved cache, which uses the same
        '<experiment>_RunNNNN.pkl' filenames) and `scanvar_bins_by_run` {} (run
        number to whole-run scan setpoints, filled by `_prepare_runs`).
        """
        super().__init__(*args, **kwargs)
        self.scattering = False
        # Separate from the temporal cache: both name their files
        # <experiment>_RunNNNN.pkl, so sharing a directory would let one analysis
        # overwrite the other's cache of the same run.
        self.cache_dir = os.path.join('XSpect_processed', 'scanvar_batches')
        # Filled by _prepare_runs: the scan setpoints of each whole run, shared by
        # every shot batch of that run.
        self.scanvar_bins_by_run = {}

    def _read_scan(self, run_file, start_index=0, end_index=None):
        """Per-shot scan variable over [start_index, end_index), and the motor name."""
        end = None if end_index == -1 else end_index
        with h5py.File(run_file, 'r') as fh:
            if 'scan' not in fh or 'var0' not in fh['scan']:
                raise ValueError('%s has no scan/var0; it is not a scan run.' % run_file)
            scanlist = list(fh['scan'].keys())
            scan = np.array(fh['scan/var0'][start_index:end])
        motorname = [item for item in scanlist if 'var0' not in item]
        motorname = [item for item in motorname if 'varStep' not in item]
        return scan, motorname

    def scan_setpoints(self, experiment, run):
        """
        The scan setpoints of a whole run, honouring end_index.

        A shot batch sees only part of a step scan, so it cannot work out the scan
        axis from its own shots. Every batch of a run takes it from here instead.
        """
        run_file = spectroscopy_run(experiment, run).run_file
        end = None
        if self.end_index is not None and self.end_index != -1:
            end = self.end_index + 1  # inclusive, as in break_into_shot_ranges
        scan, _ = self._read_scan(run_file, 0, end)
        return np.unique(scan[np.isfinite(scan)])

    def _prepare_runs(self, experiment, verbose=False):
        """
        Read the whole-run scan setpoints of every run in `self.runs`.

        Parameters
        ----------
        experiment : spectroscopy_experiment
            Experiment whose run files are read.
        verbose : bool, optional
            Accepted but not used.

        Notes
        -----
        Resets `self.scanvar_bins_by_run` and fills it with
        `scan_setpoints(experiment, run)` (the unique finite 'scan/var0' values up
        to `self.end_index`) for each run, logging the count and range of the
        setpoints. Called by the batch drivers before the Pool starts so that every
        shot batch of a run is binned onto the same axis. Raises ValueError, from
        `_read_scan`, when a run file has no 'scan/var0'.
        """
        self.scanvar_bins_by_run = {}
        for run in self.runs:
            bins = self.scan_setpoints(experiment, run)
            self.scanvar_bins_by_run[run] = bins
            self.update_status('Run %s: %d scan setpoints from %.4g to %.4g'
                               % (run, bins.shape[0], bins[0], bins[-1]))

    def combine_analyzed_runs(self, analysis, average_laser_off=False):
        """
        Sum the scanvar-binned spectra of all batches.

        Delegates to `combine_scanvar_batches`, the scan counterpart of
        `combine_runs`.

        Parameters
        ----------
        analysis : XESAnalysis
            Supplies `combine_scanvar_batches`.
        average_laser_off : bool, optional
            Must be False; an averaged laser-off reference is not implemented for
            the scanvar analysis.

        Returns
        -------
        dict
            The combined arrays, also stored on this object:
            `<roi>_<arm>_scanvar_reduced_reduced` (summed spectra per setpoint),
            `..._reduced_std` (error on the sum), `..._reduced_spectrum_std`
            (pooled per-shot spread), `..._bincount`, `ipm_<arm>_scanvar_binned`,
            `ipm_<arm>_bincount`, plus `scanvar_bins`, `motorname`, `roi_list`,
            `scanvar_runs`, `total_shots` and the `<roi>_energy` axes.

        Raises
        ------
        ValueError
            If `average_laser_off` is True, or (from `combine_scanvar_batches`) if
            there are no batches or they do not share one scan axis.
        """
        if average_laser_off:
            raise ValueError('average_laser_off is not implemented for scanvar analysis.')
        return analysis.combine_scanvar_batches(self)

    def spectrum_error(self, f, reduced_key):
        """Error on a spatially reduced, scanvar-binned spectrum.

        The stored spectrum is a sum over the shots in each bin, so its error is the
        per-shot spread of the summed spectra scaled by sqrt(number of shots). Bins
        with fewer than two shots come back as NaN. Flipped to match the spectrum.
        """
        spectrum_std = getattr(f, reduced_key + '_spectrum_std')
        counts = getattr(f, reduced_key + '_bincount')
        err = spectrum_std * np.sqrt(counts)[:, None]
        err[counts < 2] = np.nan
        return np.flip(err, axis = 1)

    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
        """
        Scanvar-binned XES for one run, or for one shot batch of it.

        Called with a shot range by primary_analysis_parallel_range, and without one
        for a whole run. Either way the scan axis is that of the whole run, so the
        batches of a run line up and combine_scanvar_batches can sum them. The
        returned object is purged down to the binned results.
        """
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0

        f=spectroscopy_run(experiment,run=run,verbose=verbose,start_index=start_index,end_index=end_index)
        analysis=XESAnalysis()
        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        # Keep the raw ipm channel under its own key. 'ipm' is the normalization
        # channel and may be replaced by the scattering signal below, so shot
        # filters should be added on 'ipm_raw' to act on the real ipm values.
        if hasattr(f, 'ipm'):
            f.ipm_raw = np.array(f.ipm)

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            if f.scattering.shape[0] != f.total_shots:
                raise ValueError('Scattering normalization has %d shots but the run has %d shots.' % (f.scattering.shape[0], f.total_shots))
            f.ipm=f.scattering[:]
            f.update_status('Normalization channel (ipm) taken from scattering: epix10k2M/azav_azav. Raw ipm retained as ipm_raw.')
        else:
            f.update_status('Normalization channel (ipm) taken from the loaded ipm key. Also available as ipm_raw.')

        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold'])

        f.scan, f.motorname = self._read_scan(f.run_file, start_index, end_index)
        if f.scan.shape[0] != f.total_shots:
            raise ValueError('scan/var0 has %d shots but the run has %d shots.' % (f.scan.shape[0], f.total_shots))
        scanvar_bins = self.scanvar_bins_by_run.get(run)
        if scanvar_bins is None:
            scanvar_bins = self.scan_setpoints(experiment, run)

        if self.use_droplets:
            analysis.droplet_reconstruction(f, self.key_epix, self.friendly_name_epix, rois = self.rois, shot_range = [start_index, end_index])
        else:
            f.load_run_key_delayed(self.key_epix,self.friendly_name_epix,rois=self.import_roi,combine = self.combine_rois)
            analysis.apply_roi(f, self.friendly_name_epix[0], rois = self.rois, combine = self.combine_rois)

        self.roi_list = [attr for attr in dir(f) if 'epix_ROI' in attr]
        self.keys_to_save.extend(['roi_list'])

        analysis.bin_scanvar(f, 'scan', scanvar_bins)
        analysis.union_shots(f,'ipm',['simultaneous','laser'])
        analysis.separate_shots(f,'ipm',['xray','laser'])
        analysis.union_shots(f,'scan',['simultaneous','laser'])
        analysis.separate_shots(f,'scan',['xray','laser'])
        analysis.union_shots(f,'scanvar_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'scanvar_indices',['xray','laser'])

        analysis.reduce_detector_1D(f, 'ipm_simultaneous_laser', 'scanvar_bins', 'scanvar_indices_simultaneous_laser', average = False)
        analysis.reduce_detector_1D(f, 'ipm_xray_not_laser', 'scanvar_bins', 'scanvar_indices_xray_not_laser', average = False)

        for ii, roi in enumerate(self.roi_list):
            if not self.use_droplets:
                analysis.filter_detector_adu(f,roi,adu_threshold=self.adu_cutoff)

            if hasattr(self, 'pixels_to_patch'):
                analysis.patch_pixels(f,roi,axis=1)
            
            if isinstance(self.angle, list) and (len(self.angle) == len(self.roi_list)):
                if self.angle[ii] !=0:
                    start = time.time()
                    setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[ii], axes = [1,2]))
                    end = time.time()
                    f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[ii], end - start))
            elif isinstance(self.angle, list) and not (len(self.angle) == len(self.roi_list)):
                f.update_status('Length of provided list of angles does not match length of provided ROIs, will apply first angle to all ROIs...')
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle[0], axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle[0], end - start))
            elif self.angle != 0 and not isinstance(self.angle, list):
                start = time.time()
                setattr(f, roi, rotate(getattr(f, roi), angle = self.angle, axes = [1,2]))
                end = time.time()
                f.update_status('Rotated %s by %f degrees. Time: %.02f' % (roi, self.angle, end - start))

            analysis.union_shots(f, roi, ['simultaneous', 'laser'])
            analysis.separate_shots(f, roi, ['xray', 'laser'])
        
            label1 = roi + '_simultaneous_laser'
            analysis.reduce_det_scanvar(f, label1, 'scanvar_indices_simultaneous_laser', 'scanvar_bins')
            label2 = roi + '_xray_not_laser'
            analysis.reduce_det_scanvar(f, label2, 'scanvar_indices_xray_not_laser', 'scanvar_bins')
        
            # _reduced_spectrum_std is the per-shot spread, flipped like the spectrum;
            # it is what combine_scanvar_batches pools across batches.
            # _reduced_std is the error on this batch's summed spectrum.
            label3 = label1 + '_scanvar_reduced'
            setattr(f, label3 + '_reduced', np.flip(np.nansum(getattr(f, label3), axis = -1), axis = 1))
            setattr(f, label3 + '_reduced_std', self.spectrum_error(f, label3))
            setattr(f, label3 + '_reduced_spectrum_std', np.flip(getattr(f, label3 + '_spectrum_std'), axis = 1))

            label4 = label2 + '_scanvar_reduced'
            setattr(f, label4 + '_reduced', np.flip(np.nansum(getattr(f, label4), axis = -1), axis = 1))
            setattr(f, label4 + '_reduced_std', self.spectrum_error(f, label4))
            setattr(f, label4 + '_reduced_spectrum_std', np.flip(getattr(f, label4 + '_spectrum_std'), axis = 1))

        # Keep only the binned results. The per-shot ROI images are tens of GB per
        # run and the h5py handle cannot be pickled, so neither can go back from a
        # Pool worker or into the run cache.
        f.roi_list = self.roi_list
        keys_to_keep = list(self.keys_to_save) + ['roi_list', 'run_shots', 'total_shots',
                                                  'scanvar_bins', 'motorname']
        for arm in ('simultaneous_laser', 'xray_not_laser'):
            keys_to_keep += ['ipm_%s_scanvar_binned' % arm, 'ipm_%s_bincount' % arm]
            for roi in self.roi_list:
                label = '%s_%s_scanvar_reduced' % (roi, arm)
                keys_to_keep += [label + '_reduced', label + '_reduced_std',
                                 label + '_reduced_spectrum_std', label + '_bincount']
        keys_to_keep += [roi + '_energy' for roi in self.roi_list]
        if hasattr(f, 'h5'):
            f.close_h5()
        f.purge_all_keys(keys_to_keep)

        return f

