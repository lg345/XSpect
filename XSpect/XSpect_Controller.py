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
    def __init__(self, verbose=False):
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
        for run_number, stats in self.run_statistics.items():
            print(f"Run Number: {run_number}")
            for key, value in stats.items():
                if key == 'Percent_XES_Hits':
                    print(f"  {key}: {value:.2f}%")
                else:
                    print(f"  {key}: {value}")
            print()  # Add a newline for better readability
            
    def update_status(self, update):
        self.status.append(update)
        self.status_datetime.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if self.verbose:
            print(update)

    def run_parser(self, run_array):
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
        self.update_status(f"Adding filter: Shot Type={shot_type}, Filter Key={filter_key}, Threshold={threshold}")
        if shot_type not in ['xray', 'laser', 'simultaneous']:
            raise ValueError('Only options for shot type are xray, laser, or simultaneous.')
        self.filters.append({'FilterType': shot_type, 'FilterKey': filter_key, 'FilterThreshold': threshold})

    def set_key_aliases(self, keys=['tt/ttCorr', 'epics/lxt_ttc', 'enc/lasDelay', 'ipm4/sum', 'tt/AMPL', 'epix_2/ROI_0_area'],
                        names=['time_tool_correction', 'lxt_ttc', 'encoder', 'ipm', 'time_tool_ampl', 'epix']):
        self.update_status("Setting key aliases.")
        if 'epix' in names:
            warnings.warn('If you plan on using delayed key loading for the epix then please define key_epix and friendly_name_epix. And do not load it here for risk of OOM')
        self.friendly_name_epix=['epix']
        self.keys = keys
        self.friendly_names = names

    def primary_analysis_loop(self, experiment, verbose=False):
        analysis = XESAnalysis()
        self.update_status(f"Starting primary analysis loop with experiment={experiment}, verbose={verbose}.")
        analyzed_runs = []
        for run in self.runs:
            analyzed_runs.append(self.primary_analysis(experiment, run, verbose))
        self.analyzed_runs = analyzed_runs
        self.update_status("Primary analysis loop completed.")

    def primary_analysis_parallel_loop(self, cores, experiment, verbose=False):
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
        self.update_status("Parallel analysis loop completed.")
        

    def primary_analysis(self):
        raise AttributeError('The primary_analysis must be implemented by the child classes.')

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
        for run in sorted(found):
            n_found = len(found[run])
            n_expected = expected.get(run, n_found)
            if n_found < n_expected:
                self.update_status(
                    f"NOT caching run {run}: only {n_found} of {n_expected} shot batches "
                    f"came back. Check this log for timeouts and raise tasktimeout; "
                    f"caching now would make the shortfall permanent.")
                self.cache_refused_runs.append((run, n_found, n_expected))
                continue
            written.append(analysis.save_run_cache(
                self, run, found[run], cache_dir=self.cache_dir,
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
        filename =  str(filename) + '_' + datetime.now().strftime("%Y-%m-%d_%H%M%S") + '.pkl'
        with open(filename, 'wb') as file:
            pickle.dump(self, file, -1)



class XESBatchAnalysis(BatchAnalysis):
    def __init__(self):
        super().__init__()

    def _prepare_runs(self, experiment, verbose=False):
        """Build the time axis on this object before the shot batches are dispatched."""
        self._resolve_time_bins()

 
    
    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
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
    def __init__(self):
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
        self.update_status(f"Starting parallel analysis loop with cores={cores}, experiment={experiment}, verbose={verbose}.")
        pool = Pool(processes=cores)
        analyzed_runs = []

        def callback(result):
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
        self.add_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self.add_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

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
        if average_laser_off:
            raise ValueError('average_laser_off is not implemented for RIXS analysis.')
        return analysis.combine_rixs_batches(self)


class RIXSBatchAnalysis_2D(_RIXSMixin, BatchAnalysis):     
    def __init__(self, *args, **kwargs):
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
        _RIXSMixin._prepare_runs(self, experiment, verbose)
        self._resolve_time_bins()

    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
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
        self.add_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self.add_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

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
    def __init__(self, *args, **kwargs):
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
        _RIXSMixin._prepare_runs(self, experiment, verbose)
        if self.time_bins is not None or self.numpoints is not None or self.time_step is not None:
            self._resolve_time_bins()

    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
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
            self.add_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
            self.add_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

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
    def __init__(self, *args, **kwargs):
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
        """Build the time axis on this object before runs are dispatched to a Pool."""
        self._resolve_time_bins()

    def primary_analysis_loop(self, experiment, verbose=False):
        self.update_status(f"Starting primary analysis loop with experiment={experiment}, verbose={verbose}.")
        analyzed_runs = []
        for run in self.runs:
            analyzed_runs.append(self.primary_analysis(experiment, run, verbose))
        self.analyzed_runs = analyzed_runs
        self.update_status("Primary analysis loop completed.")
    def primary_analysis_parallel_loop(self, cores, experiment, verbose=False):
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
        self.update_status("Parallel analysis loop completed.")
    def primary_analysis(self,experiment,run,verbose=False):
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
        self.add_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self.add_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=100
        self.filters=[]
    def primary_analysis(self,experiment,run,verbose=False):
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
    def __init__(self, *args, **kwargs):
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
        f=spectroscopy_run(experiment,run,verbose=verbose)
        analysis=XASAnalysis()
        
        f.get_run_shot_properties()    
        f.load_run_keys(self.keys,self.friendly_names)
        
        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]

        ## generate bin indices for time
        analysis.time_binning(f,self.time_bins)
        self.add_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self.add_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pass
    def primary_analysis(self,experiment,run,verbose=False):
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
    # Both decide the scanvar numbers and neither is in _CACHE_CONFIG_KEYS:
    # `scattering` swaps the normalization channel to the azimuthal average and
    # `filters` decides which shots are binned at all. See cache_config.
    cache_config_extra_keys = ('scattering', 'filters')

    def __init__(self, *args, **kwargs):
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
        self.scanvar_bins_by_run = {}
        for run in self.runs:
            bins = self.scan_setpoints(experiment, run)
            self.scanvar_bins_by_run[run] = bins
            self.update_status('Run %s: %d scan setpoints from %.4g to %.4g'
                               % (run, bins.shape[0], bins[0], bins[-1]))

    def combine_analyzed_runs(self, analysis, average_laser_off=False):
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

