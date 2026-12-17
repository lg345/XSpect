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
from collections import defaultdict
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
        self.keys_to_save=['start_index','end_index','run_file','run_number','verbose','status','status_datetime','epix_ROI_1_summed','epix_summed']
        self.patch_mode='average'
        self.arbitrary_filter=False
        self.hitfind=False
        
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
        pool = Pool(processes=cores)
        analyzed_runs = []

        def callback(result):
            analyzed_runs.append(result)

        with tqdm(total=len(self.runs), desc="Processing Runs", unit="Run") as pbar:
            for analyzed_run in pool.imap(partial(self.primary_analysis, experiment=experiment, verbose=verbose), self.runs):
                pbar.update(1)
                analyzed_runs.append(analyzed_run)

        pool.close()
        pool.join()

        analyzed_runs = [analyzed_run for analyzed_run in sorted(analyzed_runs, key=lambda x: (x.run_number, x.end_index))]
        self.analyzed_runs = analyzed_runs
        self.update_status("Parallel analysis loop completed.")
        

    def primary_analysis(self):
        raise AttributeError('The primary_analysis must be implemented by the child classes.')

    def parse_run_shots(self, experiment, verbose=False):
        self.update_status("Parsing run shots.")
        run_shots_dict = {}
        for run in self.runs:
            f = spectroscopy_run(experiment, run, verbose=verbose, end_index=self.end_index)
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



    def primary_analysis_parallel_range(self, cores, experiment, increment, start_index=None, end_index=None, verbose=False, method=None, tasktimeout=30):
        analysis = XESAnalysis()
        self.update_status("Starting parallel analysis with shot ranges.")
        self.parse_run_shots(experiment, verbose)
        self.break_into_shot_ranges(increment)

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

        self.update_status(f"Combining analyzed_runs for each ROI.")

        analysis.combine_runs(self)

        self.update_status(f"Analysis completed!")

    def saveobject(self, filename):
        filename =  str(filename) + '_' + datetime.now().strftime("%Y-%m-%d_%H%M%S") + '.pkl'
        with open(filename, 'wb') as file:
            pickle.dump(self, file, -1)

def analyze_single_run(args):
    obj,experiment, run, shot_ranges, verbose = args
    return obj.primary_analysis_range(expFeriment, run, shot_ranges, verbose)



class XESBatchAnalysis(BatchAnalysis):
    def __init__(self):
        super().__init__()

 
    
    def primary_analysis(self,experiment,run,verbose=False,start_index=None,end_index=None):
        if end_index==None:
            end_index=self.end_index
        if start_index==None:
            try:
                start_index=self.start_index
            except AttributeError:
                start_index=0
        self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        f.load_run_keys(self.keys,self.friendly_names)
        f.load_run_key_delayed(self.key_epix,self.friendly_name_epix)
        f.get_run_shot_properties()
        analysis=XESAnalysis()
        analysis.reduce_detector_spatial(f,'epix', rois=self.rois,adu_cutoff=self.adu_cutoff)
        analysis.filter_detector_adu(f,'epix',adu_threshold=self.adu_cutoff)
        analysis.union_shots(f,'epix_ROI_1',['simultaneous','laser'])
        analysis.separate_shots(f,'epix_ROI_1',['xray','laser'])
        self.bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
        analysis.time_binning(f,self.bins,lxt_key=self.lxt_key)
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])
        analysis.reduce_detector_temporal(f,'epix_ROI_1_simultaneous_laser','timing_bin_indices_simultaneous_laser',average=False)
        analysis.reduce_detector_temporal(f,'epix_ROI_1_xray_not_laser','timing_bin_indices_xray_not_laser',average=False)
        analysis.normalize_xes(f,'epix_ROI_1_simultaneous_laser_time_binned')
        analysis.normalize_xes(f,'epix_ROI_1_xray_not_laser_time_binned')   
        if self.pixels_to_patch.any()!=None:
            analysis.pixels_to_patch=self.pixels_to_patch
        f.close_h5()
        analysis.make_energy_axis(f,f.epix_ROI_1.shape[1],A=self.crystal_detector_distance,R=self.crystal_radius,d=self.crystal_d_space)
        for fil in self.filters:
            analysis.filter_shots(f,fil['FilterType'],fil['FilterKey'],fil['FilterThreshold'])                                                                      
        
        return f
    
class XESBatchAnalysisRotation(XESBatchAnalysis):
    def __init__(self):
        super().__init__()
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
        if self.time_bins is None:
            if self.numpoints is not None:
                self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
            if self.time_step is not None:
                self.time_bins = np.arange(self.mintime, self.maxtime+self.time_step, self.time_step)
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
            analysis.reduce_detector_1D(f, label3, 'time_bins', 'timing_bin_indices_simultaneous_laser', average = False)
            # analysis.reduce_detector_temporal(f, label3, 'timing_bin_indices_simultaneous_laser', average = False)
            self.keys_to_save.extend([label3 + '_time_binned', label3 + '_bincount', label3 + '_std'])     
            
            label4 = label2 + '_reduced'
            analysis.reduce_detector_1D(f, label4, 'time_bins', 'timing_bin_indices_xray_not_laser', average = False)
            # analysis.reduce_detector_temporal(f, label4, 'timing_bin_indices_xray_not_laser', average = False)
            self.keys_to_save.extend([label4 + '_time_binned', label4 + '_bincount', label4 + '_std'])

            ## Generate energy axis for ROI based on crystal parameters supplied in crystal dictionary
            ## If crystal dictionaries not supplied, use defined d spacing, crystal radius, and detector distance
            pixels = getattr(f, label3 + '_time_binned').shape[1]

            if hasattr(self, 'crystal_dict'):
                if isinstance(self.crystal_dict, dict) and self.crystal_dict != {}:
                    vH = vonHamos()
                    crystal = self.crystal_dict['crystal']
                    h = self.crystal_dict['h']
                    k = self.crystal_dict['k']
                    l = self.crystal_dict['l']
                    d_space = vH.dspacing(crystal, h, k, l)
                    
                    radius = self.crystal_dict['radius']
                    detector_distance = self.crystal_dict['detector_distance']
                elif isinstance(self.crystal_dict, list) and self.crystal_dict != []:
                    vH = vonHamos()
                    if len(self.crystal_dict) == len(self.roi_list):
                        crystal = self.crystal_dict[ii]['crystal']
                        h = self.crystal_dict[ii]['h']
                        k = self.crystal_dict[ii]['k']
                        l = self.crystal_dict[ii]['l']
                        d_space = vH.dspacing(crystal, h, k, l)
                        
                        radius = self.crystal_dict[ii]['radius']
                        detector_distance = self.crystal_dict[ii]['detector_distance']
                    else:
                        crystal = self.crystal_dict[0]['crystal']
                        h = self.crystal_dict[0]['h']
                        k = self.crystal_dict[0]['k']
                        l = self.crystal_dict[0]['l']
                        d_space = vH.dspacing(crystal, h, k, l)
                        
                        radius = self.crystal_dict[0]['radius']
                        detector_distance = self.crystal_dict[0]['detector_distance']
                else:
                    d_space = self.crystal_d_space
                    radius = self.crystal_radius
                    detector_distance = self.crystal_detector_distance
                    
                analysis.make_energy_axis(f, pixels, A=detector_distance, R=radius, d=d_space, name = roi)

            self.keys_to_save.extend([roi + '_energy'])
            

        f.purge_all_keys(self.keys_to_save)

        return f

    def primary_analysis_range(self, experiment, run, shot_ranges, verbose=False, method=None):
        try:
            if method is None:
                method = self.primary_analysis 
            start, end = shot_ranges
            return method(run=run, experiment=experiment, start_index=start, end_index=end, verbose=verbose)
        except Exception as e:
            # Return or log the exception with enough details
            return {"error": str(e), "run": run, "shot_ranges": shot_ranges}


    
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
            
        
class RIXSBatchAnalysis_2D(BatchAnalysis):     
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mintime=None
        self.maxtime=None
        self.numpoints=None
        self.time_step=None
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=90
        self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
        self.filters=[]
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
        
        if self.time_bins is None:
            if self.numpoints is not None:
                self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
            if self.time_step is not None:
                self.time_bins = np.arange(self.mintime, self.maxtime+self.time_step, self.time_step)

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
        
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        analysis=XESAnalysis()

        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        if hasattr(self, 'pixels_to_patch'):
            analysis.pixels_to_patch=self.pixels_to_patch

        analysis.time_binning(f, self.time_bins)
        self.keys_to_save.extend(['time_bins'])
        self.add_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self.add_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

        analysis.energy_binning(f,self.energy_bins,'energy')

        for fil in self.filters:
            analysis.filter_shots(f, fil['FilterType'], fil['FilterKey'], fil['FilterThreshold'])
    
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])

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
            self.keys_to_save.extend([label3 + '_time_binned', label3 + '_bincount', label3 + '_std'])
            
            label4 = label2 + '_reduced'
            analysis.reduce_detector_2D(f, label4, 'time_bins', 'timing_bin_indices_simultaneous_laser', 'energy_bins', 'energy_bin_indices_simultaneous_laser', average = False)
            self.keys_to_save.extend([label4 + '_time_binned', label4 + '_bincount', label4 + '_std'])

            pixels = getattr(f, label3 + '_time_binned').shape[1]

            if hasattr(self, 'crystal_dict'):
                if isinstance(self.crystal_dict, dict) and self.crystal_dict != {}:
                    vH = vonHamos()
                    crystal = self.crystal_dict['crystal']
                    h = self.crystal_dict['h']
                    k = self.crystal_dict['k']
                    l = self.crystal_dict['l']
                    d_space = vH.dspacing(crystal, h, k, l)
                    
                    radius = self.crystal_dict['radius']
                    detector_distance = self.crystal_dict['detector_distance']
                elif isinstance(self.crystal_dict, list) and self.crystal_dict != []:
                    vH = vonHamos()
                    if len(self.crystal_dict) == len(self.roi_list):
                        crystal = self.crystal_dict[ii]['crystal']
                        h = self.crystal_dict[ii]['h']
                        k = self.crystal_dict[ii]['k']
                        l = self.crystal_dict[ii]['l']
                        d_space = vH.dspacing(crystal, h, k, l)
                        
                        radius = self.crystal_dict[ii]['radius']
                        detector_distance = self.crystal_dict[ii]['detector_distance']
                    else:
                        crystal = self.crystal_dict[0]['crystal']
                        h = self.crystal_dict[0]['h']
                        k = self.crystal_dict[0]['k']
                        l = self.crystal_dict[0]['l']
                        d_space = vH.dspacing(crystal, h, k, l)
                        
                        radius = self.crystal_dict[0]['radius']
                        detector_distance = self.crystal_dict[0]['detector_distance']
                else:
                    d_space = self.crystal_d_space
                    radius = self.crystal_radius
                    detector_distance = self.crystal_detector_distance
                    
                analysis.make_energy_axis(f, pixels, A=detector_distance, R=radius, d=d_space, name = roi)

            self.keys_to_save.extend([roi + '_energy'])
            

        f.purge_all_keys(self.keys_to_save)

        return f
        
class RIXSBatchAnalysis_1D(BatchAnalysis):     
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.numpoints=None
        self.time_step=None
        self.minenergy=7.105
        self.maxenergy=7.135
        self.numpoints_energy=90
        self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
        self.filters=[]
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
        
        if self.time_bins is None:
            if self.numpoints is not None:
                self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
            if self.time_step is not None:
                self.time_bins = np.arange(self.mintime, self.maxtime+self.time_step, self.time_step)

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
        
        f=spectroscopy_run(experiment,run,verbose=verbose,start_index=start_index,end_index=end_index)
        analysis=XESAnalysis()

        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        if hasattr(self, 'pixels_to_patch'):
            analysis.pixels_to_patch=self.pixels_to_patch

        analysis.time_binning(f, self.time_bins)
        self.keys_to_save.extend(['time_bins'])
        self.add_filter('xray', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))
        self.add_filter('simultaneous', 'delays', (min(f.time_bins_centered), max(f.time_bins_centered)))

        analysis.energy_binning(f,self.energy_bins,'energy')

        for fil in self.filters:
            analysis.filter_shots(f, fil['FilterType'], fil['FilterKey'], fil['FilterThreshold'])
    
        analysis.union_shots(f,'timing_bin_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'timing_bin_indices',['xray','laser'])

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
            self.keys_to_save.extend([label3 + '_time_binned', label3 + '_bincount', label3 + '_std'])
            
            label4 = label2 + '_reduced'
            analysis.reduce_detector_1D(f, label4, 'energy_bins', 'energy_bin_indices_xray_not_laser', average = False)
            self.keys_to_save.extend([label4 + '_time_binned', label4 + '_bincount', label4 + '_std'])

            pixels = getattr(f, label3 + '_time_binned').shape[1]

            if hasattr(self, 'crystal_dict'):
                if isinstance(self.crystal_dict, dict) and self.crystal_dict != {}:
                    vH = vonHamos()
                    crystal = self.crystal_dict['crystal']
                    h = self.crystal_dict['h']
                    k = self.crystal_dict['k']
                    l = self.crystal_dict['l']
                    d_space = vH.dspacing(crystal, h, k, l)
                    
                    radius = self.crystal_dict['radius']
                    detector_distance = self.crystal_dict['detector_distance']
                elif isinstance(self.crystal_dict, list) and self.crystal_dict != []:
                    vH = vonHamos()
                    if len(self.crystal_dict) == len(self.roi_list):
                        crystal = self.crystal_dict[ii]['crystal']
                        h = self.crystal_dict[ii]['h']
                        k = self.crystal_dict[ii]['k']
                        l = self.crystal_dict[ii]['l']
                        d_space = vH.dspacing(crystal, h, k, l)
                        
                        radius = self.crystal_dict[ii]['radius']
                        detector_distance = self.crystal_dict[ii]['detector_distance']
                    else:
                        crystal = self.crystal_dict[0]['crystal']
                        h = self.crystal_dict[0]['h']
                        k = self.crystal_dict[0]['k']
                        l = self.crystal_dict[0]['l']
                        d_space = vH.dspacing(crystal, h, k, l)
                        
                        radius = self.crystal_dict[0]['radius']
                        detector_distance = self.crystal_dict[0]['detector_distance']
                else:
                    d_space = self.crystal_d_space
                    radius = self.crystal_radius
                    detector_distance = self.crystal_detector_distance
                    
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
    def primary_analysis_loop(self, experiment, verbose=False):
        self.update_status(f"Starting primary analysis loop with experiment={experiment}, verbose={verbose}.")
        analyzed_runs = []
        for run in self.runs:
            analyzed_runs.append(self.primary_analysis(experiment, run, verbose))
        self.analyzed_runs = analyzed_runs
        self.update_status("Primary analysis loop completed.")
    def primary_analysis_parallel_loop(self, cores, experiment, verbose=False):
        self.update_status(f"Starting parallel analysis loop with cores={cores}, experiment={experiment}, verbose={verbose}.")
        pool = Pool(processes=cores)
        analyzed_runs = []

        def callback(result):
            analyzed_runs.append(result)

        with tqdm(total=len(self.runs), desc="Processing Runs", unit="Run") as pbar:
            for analyzed_run in pool.imap(partial(self.primary_analysis, experiment=experiment, verbose=verbose), self.runs):
                pbar.update(1)
                analyzed_runs.append(analyzed_run)

        pool.close()
        pool.join()

        analyzed_runs = [analyzed_run for analyzed_run in sorted(analyzed_runs, key=lambda x: (x.run_number, x.end_index))]
        self.analyzed_runs = analyzed_runs
        self.update_status("Parallel analysis loop completed.")
    def primary_analysis(self,experiment,run,verbose=False):
        f=spectroscopy_run(experiment,run,verbose=verbose)
        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)
        
        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
            
        analysis=XASAnalysis()
        
        if self.time_bins is None:
            if self.numpoints is not None:
                self.time_bins=np.linspace(self.mintime,self.maxtime,self.numpoints)
            if self.time_step is not None:
                self.time_bins = np.arange(self.mintime, self.maxtime+self.time_step, self.time_step)
                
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
        try:
            energy_val = getattr(f, 'energy_E_setpoint')
            elist = np.unique(energy_val)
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
        #analysis.reduce_detector_energy_temporal(f,'epix_simultaneous_laser','timing_bin_indices_simultaneous_laser','energy_bin_indices_simultaneous_laser',average=True)
        #analysis.reduce_detector_energy_temporal(f,'epix_xray_not_laser','timing_bin_indices_xray_not_laser','energy_bin_indices_xray_not_laser',average=True)
        #analysis.reduce_detector_energy_temporal(f,'ipm_simultaneous_laser','timing_bin_indices_simultaneous_laser','energy_bin_indices_simultaneous_laser',average=True)
        #analysis.reduce_detector_energy_temporal(f,'ipm_xray_not_laser','timing_bin_indices_xray_not_laser','energy_bin_indices_xray_not_laser',average=True)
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

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
        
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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pass

    def primary_analysis(self,experiment,run,verbose=False):
        f=spectroscopy_run(experiment,run=run,verbose=True)
        analysis=XESAnalysis()
        f.get_run_shot_properties()
        f.load_run_keys(self.keys,self.friendly_names)

        if self.scattering==True:
            f.load_sum_run_scattering('epix10k2M/azav_azav')
            f.ipm=f.scattering[:]
            
        with h5py.File(f.run_file, 'r') as fh:
            try:
                scanlist = list(fh['scan'].keys())
                setattr(f, 'scan', fh['scan/var0'][:])
                motorname = [item for item in scanlist if 'var0' not in item]
                motorname = [item for item in motorname if 'varStep' not in item]
                setattr(f, 'motorname', motorname)
            except:
                pass

        if self.use_droplets:
            analysis.droplet_reconstruction(f, self.key_epix, self.friendly_name_epix, rois = self.rois, shot_range = [self.start_index, self.end_index])
        else:
            f.load_run_key_delayed(self.key_epix,self.friendly_name_epix,rois=self.import_roi,combine = self.combine_rois)
            analysis.apply_roi(f, self.friendly_name_epix[0], rois = self.rois, combine = self.combine_rois)

        self.roi_list = [attr for attr in dir(f) if 'epix_ROI' in attr]
        self.keys_to_save.extend(['roi_list'])

        analysis.bin_uniques(f,'scan')
        analysis.union_shots(f,'ipm',['simultaneous','laser'])
        analysis.separate_shots(f,'ipm',['xray','laser'])
        analysis.union_shots(f,'scan',['simultaneous','laser'])
        analysis.separate_shots(f,'scan',['xray','laser'])
        analysis.union_shots(f,'scanvar_indices',['simultaneous','laser'])
        analysis.separate_shots(f,'scanvar_indices',['xray','laser'])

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
        
            label3 = label1 + '_scanvar_reduced'
            setattr(f, label3 + '_reduced', np.flip(np.nansum(getattr(f, label3), axis = -1), axis = 1))
            # self.keys_to_save.extend([label3 + '_time_binned', label3 + '_bincount', label3 + '_std'])
            
            label4 = label2 + '_scanvar_reduced'
            setattr(f, label4 + '_reduced', np.flip(np.nansum(getattr(f, label4), axis = -1), axis = 1))
            # self.keys_to_save.extend([label4 + '_time_binned', label4 + '_bincount', label4 + '_std'])
        
        # analysis.reduce_det_scanvar(f,'epix_simultaneous_laser','scanvar_indices_simultaneous_laser','scanvar_bins')
        # analysis.reduce_det_scanvar(f,'epix_xray_not_laser','scanvar_indices_xray_not_laser','scanvar_bins')
        # ipm binned per scan step so each step can be normalized by its own incident flux
        analysis.reduce_det_scanvar(f,'ipm_simultaneous_laser','scanvar_indices_simultaneous_laser','scanvar_bins')
        analysis.reduce_det_scanvar(f,'ipm_xray_not_laser','scanvar_indices_xray_not_laser','scanvar_bins')


        return f

