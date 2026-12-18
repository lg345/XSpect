import h5py
#import psana
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import  rotate
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit,minimize
import multiprocessing
import os
from functools import partial
import time
import sys
import argparse
from datetime import datetime
import tempfile
from XSpect.XSpect_Analysis import *
from XSpect.XSpect_Controller import *
from scipy.interpolate import interp2d

# numpy 2.x renamed trapz to trapezoid
_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


def _interp2d_available():
    # interp2d was removed in SciPy 1.14; the name still imports but raises on use
    try:
        interp2d([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]])
        return True
    except Exception:
        return False

class SpectroscopyVisualization:                
    def __init__(self):
        pass
    def plot_2d_spectrum(self,run,detector_key):
        spectrum= getattr(run, detector_key)
        vmin, vmax = np.percentile(spectrum, [1,99])
        fig,ax=plt.subplots(1,1)
        im=ax.imshow(spectrum, vmin=vmin, vmax=vmax, origin='lower',aspect='auto')
    
    def plot_2d_difference_spectrum(self,run,detector_keys):
        spectrum_1= getattr(run, detector_keys[0])
        spectrum_2= getattr(run, detector_keys[1])
        spectrum=spectrum_1-spectrum_2
        vmin, vmax = np.percentile(spectrum, [1,99])

        fig,ax=plt.subplots(1,1)
        im=ax.imshow(spectrum, vmin=vmin, vmax=vmax, origin='lower',aspect='auto')
        run.difference_spectrum=spectrum

    def make_energy_axis(self, A, R,  mm_per_pixel=0.05, d=0.895):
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
        gl = np.arange(np.shape(self.summed_xes)[0], dtype=np.float64)
        gl *= pix
        ll = gl / 2 - (np.amax(gl) - np.amin(gl)) / 4
        factor = 1.2398e4
        xaxis = factor / (2.0 * d * np.sin(np.arctan(R / (ll + A))))
        
        self.energy=xaxis[::-1]
        
class XESVisualization(SpectroscopyVisualization):
    def __init__(self):
        self.vmin=-0.1
        self.vmax=0.1
        pass
    def plot_1d_XES(self, run, detector_key, target_key, low=-np.inf,high=np.inf,axis=0):
        target=getattr(run,target_key)
        intensities=getattr(run,detector_key)
        if hasattr(run,run.xes_line+'_energy'):        
            idxlow=np.argmin(np.abs(target-low))
            idxhigh=np.argmin(np.abs(target-high))
            cut=np.nanmean(intensities[idxlow:idxhigh,:],axis=axis)
            plt.plot(getattr(run,run.xes_line+'_energy'),cut)
            run.current_cut=cut
        else:
            raise ValueError('There is no energy axis in this object')
    
    def combine_spectra(self,xes_analysis,xes_key,xes_laser_key,dark_cutoff=None, sub_mode=None):
        xes=getattr(xes_analysis.analyzed_runs[0],xes_key)
        xes_laser=getattr(xes_analysis.analyzed_runs[0],xes_laser_key)
        summed_laser_off=np.zeros_like(xes)
        summed_laser_on=np.zeros_like(xes_laser)
        for run in xes_analysis.analyzed_runs:
            summed_laser_on+=getattr(run,xes_laser_key)
            summed_laser_off+=getattr(run,xes_key)
                
        self.summed_laser_on=summed_laser_on
        self.summed_laser_off=summed_laser_off
        
        analysis=XESAnalysis()
        analysis.normalize_xes(self,'summed_laser_on')
        analysis.normalize_xes(self,'summed_laser_off')

        if dark_cutoff != None :
            #self.summed_laser_off=self.summed_laser_off[:dark_cutoff]+self.summed_laser_on[:dark_cutoff]
            
            print('Warning this dark will be based on ALL shots below a time index.')
            analysis.normalize_xes(self,'summed_laser_off')
            self.summed_laser_off_normalized = np.nanmean((self.summed_laser_off_normalized[:dark_cutoff,:]+self.summed_laser_on_normalized[:dark_cutoff,:])/2,axis=0)
            #self.summed_laser_off_normalized=np.nanmean(self.summed_laser_off_normalized,axis=0)
            self.summed_laser_off_normalized=np.tile(self.summed_laser_off_normalized, (np.shape(self.summed_laser_on_normalized)[0], 1))

        xes_analysis.summed_laser_on_normalized=self.summed_laser_on_normalized
        xes_analysis.summed_laser_off_normalized=self.summed_laser_off_normalized

        if sub_mode == "avg_all_laser_off":
            print("in sub mode")
            # Sum laser_on spectra along energy axis to get 1D array of normalization factors for each time bin
            norm_laser_on = np.nansum(self.summed_laser_on, axis = 1)
            # Normalize laser on. Need to transpose summed_laser_on to match dimension of 1D normalization array and then retranspose
            on = np.divide(self.summed_laser_on.T, norm_laser_on).T
            # Combine laser off across all time bins and tile to make 2D array
            laser_off_t_sum = np.nansum(self.summed_laser_off, axis = 0)
            laser_off_tiled = np.tile(laser_off_t_sum, (self.summed_laser_off.shape[0],1))
            # Normalize tiled laser off array
            norm_factor = np.divide(np.nansum(on), np.nansum(laser_off_tiled))
            laser_off_avg_all = norm_factor * laser_off_tiled
            # Assign laser_on and off to xes_analysis
            xes_analysis.summed_laser_on_normalized = on
            xes_analysis.summed_laser_off_normalized = laser_off_avg_all


    def combine_static_spectra(self,xes_analysis,xes_key):
        xes=getattr(xes_analysis.analyzed_runs[0],xes_key)     
        summed_laser_off=np.zeros_like(xes)       
        for run in xes_analysis.analyzed_runs: 
            current_xes=getattr(run,xes_key)
            if not np.isnan(current_xes).any():
                summed_laser_off+=current_xes
        self.summed_xes=summed_laser_off


           
    def plot_2d_difference_spectrum(self,xes_analysis):
        laser_on_spectrum=xes_analysis.summed_laser_on_normalized
        laser_off_spectrum=xes_analysis.summed_laser_off_normalized
        difference_spectrum=laser_on_spectrum-laser_off_spectrum
        self.difference_spectrum=difference_spectrum
        try:
            energy=xes_analysis.analyzed_runs[0].kbeta_energy
        except:
            energy=np.linspace(0,np.shape(laser_on_spectrum),1)
        #vmin, vmax = np.percentile(difference_spectrum, [0,99])
        plt.figure(dpi=100)
        plt.imshow(difference_spectrum.T, cmap='RdBu', vmin=self.vmin, vmax=self.vmax, origin='lower',aspect='auto')
        plt.colorbar()
        plt.xlabel('Time (ps)')
        plt.ylabel('Energy (keV)')
        setattr(xes_analysis,'difference_spectrum',difference_spectrum)

    def normalize_spectrum(self, low, high,y=None):
        """
        Normalize the spectrum (x, y) to unity based on the specified range [low, high].

        Parameters:
        x (np.ndarray): Energy values.
        y (np.ndarray): Intensity values.
        low (float): Lower bound of the energy range for normalization.
        high (float): Upper bound of the energy range for normalization.
        
        
        Returns:
        np.ndarray: Normalized intensity values.
        """
        if not isinstance(y, np.ndarray):
            y=self.background_subtracted
        x=self.energy
        mask = (x >= low) & (x <= high)
        area = np.abs(_trapezoid(y[mask], x[mask]))
        if area == 0:
            raise ValueError("The area for normalization is zero, normalization cannot be performed.")
        normalized_y = y / area
        setattr(self,'normalized',normalized_y)
        return normalized_y
    
    def normalize_peak(self, low, high,y=None):
        """
        Normalize the spectrum (x, y) to unity based on the specified range [low, high].

        Parameters:
        x (np.ndarray): Energy values.
        y (np.ndarray): Intensity values.
        low (float): Lower bound of the energy range for normalization.
        high (float): Upper bound of the energy range for normalization.
        
        Returns:
        np.ndarray: Normalized intensity values.
        """
        y=self.background_subtracted
        x=self.energy
        mask = (x >= low) & (x <= high)
        y_peak = np.max(y[mask])
        if y_peak == 0:
            raise ValueError("The peak for normalization is zero, normalization cannot be performed.")
        normalized_peak = y / y_peak
        setattr(self,'normalized_peak',normalized_peak)

    def laser_off_check(self, xes_analysis, key_laser_off, indices_to_plot=[0], x_lims=None):
        laser_off = []
        summed = []
        for x in xes_analysis.analyzed_runs:
            data = np.nansum(getattr(x, key_laser_off), axis = 0)
            laser_off.append(data)
            data = np.nansum(getattr(x,key_laser_off))
            summed.append(data)
        xes_analysis.all_runs_laser_off_normalized = np.divide(np.array(laser_off).T, np.array(summed)).T

        plt.figure(figsize=(7,7))
        plt.subplot(2, 1, 1)
        for x in indices_to_plot:
            plt.plot(laser_off[x]/summed[x], label = "Analyzed run increment " + str(x) + ": " + str(summed[x].round(1)))
            plt.legend(fontsize=8)
            plt.xlabel("Pixel")
            plt.ylabel("Summed Intensity")
            plt.xlim(x_lims)
        plt.subplot(2, 1, 2)
        plt.plot(np.arange(len(summed)), summed, color='tab:orange')
        plt.scatter(np.arange(len(summed)), summed, s=20)
        plt.xlabel("Shot_batch")
        plt.ylabel("Total Laser Off Intensity")
        plt.tight_layout()

    def diff_slice(self, analysis_object, diff_key = 'epix_ROI_1_summed_difference_normalized', 
                   off_key = 'epix_ROI_1_summed_laser_off_normalized', err_key = 'epix_ROI_1_summed_difference_normalized_std',
                   plot = 'Energy', indices = [], xlims = None, figure_size = (6,8)):

        print(f"Plotting {plot} spectra using keys: {diff_key} and {off_key}")
        diff = getattr(analysis_object, diff_key)
        off = getattr(analysis_object, off_key)
        err = getattr(analysis_object, err_key)

        if plot == 'Energy':
            plt.figure(figsize=figure_size)
            plt.subplot(3, 1, (1,2))
            for i in indices:
                x = np.arange(len(diff[i,:]))
                y = diff[i,:]
                sigma_3 = err[i,:]*3 # 3 sigma error
                ymax = y + sigma_3
                ymin = y - sigma_3
                plt.fill_between(x, ymin, ymax, alpha=0.5, label=str(analysis_object.time_bins[i].round(2)) + ' ps - 3$\\sigma$')
                plt.plot(x, y, linewidth=1)
                plt.xlim(xlims)
                plt.xlabel("Pixel")
                plt.ylabel("Difference")
                plt.title('Runs: ' + str(analysis_object.runs), fontsize=10)
                plt.minorticks_on()
                plt.legend(fontsize = 10)
            plt.subplot(3, 1, 3)
            plt.plot(np.arange(len(off[0,:])), off[0,:], color = 'k', label = "Laser off")
            plt.xlim(xlims)
            plt.minorticks_on()
            plt.xlabel("Pixels")
            plt.ylabel("Intensity")
            plt.legend(fontsize = 10)
            plt.tight_layout()
    
        if plot == 'Time':
            plt.figure(figsize=figure_size)
            if type(indices) is list: 
                # If a list of int indices iterate plotting each spectrum
                if type(indices[0]) is int: 
                    for i in indices:
                        x = analysis_object.time_bins
                        y = diff[:,i]
                        sigma_3 = err[:,i]*3 # 3 sigma error
                        ymax = y + sigma_3
                        ymin = y - sigma_3

                        plt.fill_between(x, ymin, ymax, alpha=0.5, label='Pixel ' + str(i) + ' - 3$\\sigma$')
                        plt.plot(x, y, linewidth=1)
                        plt.xlim(xlims)
                        plt.xlabel("Time [ps]")
                        plt.ylabel("Difference")
                        plt.minorticks_on() 
                        plt.title('Runs: ' + str(analysis_object.runs), fontsize=10)
                        plt.legend()
                    plt.tight_layout()

                # If a list of list of int indices ranges iterate summing each list of ints and then plotting the averaged trace
                elif type(indices[0]) is list:
                    for i in indices:
                        x = analysis_object.time_bins
                        y = np.nansum(diff[:,i[0]:i[1]], axis = 1)
                        y_norm = (1/_trapezoid(y))
                        y = y_norm * y
                        error = np.sqrt(np.nansum(err[:,i[0]:i[1]]**2, axis = 1))
                        error = y_norm * error
                        sigma_3 = error*3 # 3 sigma error
                        ymax = y + sigma_3
                        ymin = y - sigma_3

                        pixel_range = str(i[0]) + ' - ' + str(i[1])
                        plt.fill_between(x, ymin, ymax, alpha=0.5, label=pixel_range + ' - 3$\\sigma$')
                        plt.plot(x, y, linewidth=1)
                        plt.xlim(xlims)
                        plt.xlabel("Time [ps]")
                        plt.ylabel("Difference")
                        plt.minorticks_on()
                        plt.title('Runs: ' + str(analysis_object.runs), fontsize=10)
                        plt.legend()
                    plt.tight_layout()

def _first_attr(obj, *names):
    # the legacy controller renamed ccm -> energy (xcs101632226); accept either so
    # analysis objects and pickles from before the rename still plot
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    raise AttributeError('none of %s found on %s' % (names, type(obj).__name__))

class XASVisualization(SpectroscopyVisualization):
    def __init__(self):
        # None: each 2D difference plot is scaled to its own data; set both to pin the scale
        self.vmin=None
        self.vmax=None
        pass
    def plot_XAS(self,run,detector_key,ccm_key):
        det=getattr(run,detector_key)
        ccm=getattr(run,ccm_key)
        plt.plot(ccm,det)
    


    def combine_spectra(self, xas_analysis, xas_laser_key, xas_key, norm_laser_key, norm_key, interpolate=False):
        xas = getattr(xas_analysis.analyzed_runs[0], xas_key)
        xas_laser = getattr(xas_analysis.analyzed_runs[0], xas_laser_key)
        norm = getattr(xas_analysis.analyzed_runs[0], norm_key)
        norm_laser = getattr(xas_analysis.analyzed_runs[0], norm_laser_key)

        try:
            energy_bins = _first_attr(xas_analysis.analyzed_runs[0], 'energies', 'ccm_energies')
            setattr(xas_analysis, 'energy_bins', energy_bins)
        except AttributeError:
            # only needed when interpolate=True
            energy_bins = getattr(xas_analysis, 'energy_bins', getattr(xas_analysis, 'ccm_bins', None))

        if interpolate:
            # Interpolation needs a per-run energy axis (`energies`), which the controllers
            # no longer write, and SciPy >= 1.14 has no interp2d. Sum the runs directly
            # instead, which is exact when every run was binned onto the same axis.
            axes = [getattr(run, 'energies', getattr(run, 'ccm_energies', None)) for run in xas_analysis.analyzed_runs]
            if any(axis is None for axis in axes) or not _interp2d_available():
                first = getattr(xas_analysis.analyzed_runs[0], 'energy_bins', None)
                same_axis = first is not None and all(
                    getattr(run, 'energy_bins', None) is not None and np.array_equal(run.energy_bins, first)
                    for run in xas_analysis.analyzed_runs)
                print('combine_spectra: interpolation unavailable (%s); summing the runs directly%s.'
                      % ('no per-run energies' if any(axis is None for axis in axes) else 'SciPy has no interp2d',
                         '' if same_axis else ', although the runs do not share one energy axis'))
                interpolate = False

        summed_laser_on = np.zeros_like(xas_laser)
        summed_laser_off = np.zeros_like(xas)
        summed_norm_on = np.zeros_like(norm_laser)
        summed_norm_off = np.zeros_like(norm)

        for idx, run in enumerate(xas_analysis.analyzed_runs):
            if idx > 0 and interpolate:
                ccm = _first_attr(run, 'energies', 'ccm_energies')
                time = np.arange(xas_laser.shape[0])  # assuming time axis is the first dimension

                interp_laser_on = interp2d(ccm, time, getattr(run, xas_laser_key), fill_value=0, bounds_error=False)
                interp_laser_off = interp2d(ccm, time, getattr(run, xas_key), fill_value=0, bounds_error=False)
                interp_norm_on = interp2d(ccm, time, getattr(run, norm_laser_key), fill_value=0, bounds_error=False)
                interp_norm_off = interp2d(ccm, time, getattr(run, norm_key), fill_value=0, bounds_error=False)

                for t in time:
                    summed_laser_on[t, :] += interp_laser_on(energy_bins, t)
                    summed_laser_off[t, :] += interp_laser_off(energy_bins, t)
                    summed_norm_on[t, :] += interp_norm_on(energy_bins, t)
                    summed_norm_off[t, :] += interp_norm_off(energy_bins, t)
            else:
                summed_laser_on += np.array(getattr(run, xas_laser_key))
                summed_laser_off += np.array(getattr(run, xas_key))
                summed_norm_on += np.array(getattr(run, norm_laser_key))
                summed_norm_off += np.array(getattr(run, norm_key))

        xas_analysis.summed_laser_on = summed_laser_on
        xas_analysis.summed_laser_off = summed_laser_off
        xas_analysis.summed_norm_on = summed_norm_on
        xas_analysis.summed_norm_off = summed_norm_off


    def plot_2d_difference_spectrum(self,xas_analysis,vmin=None,vmax=None,alldarks=False):
        laser_on_spectrum=xas_analysis.summed_laser_on/xas_analysis.summed_norm_on
        laser_off_spectrum=np.divide(np.nansum(xas_analysis.summed_laser_off,axis=0),np.nansum(xas_analysis.summed_norm_off,axis=0))
        self.laser_on=laser_on_spectrum
        self.laser_off=laser_off_spectrum
        # laser_off is already pooled over time bins above, so alldarks only matters
        # if a per-time-bin (2D) dark ever reaches this point
        if alldarks and np.ndim(laser_off_spectrum) == 2:
            laser_off_spectrum = np.nanmean(laser_off_spectrum, axis=0)
        difference_spectrum=laser_on_spectrum-laser_off_spectrum

        self.difference_spectrum=difference_spectrum
        setattr(xas_analysis,'difference_spectrum',difference_spectrum)
        setattr(xas_analysis,'laser_on_spectrum',laser_on_spectrum)
        setattr(xas_analysis,'laser_off_spectrum',laser_off_spectrum)
#         vmin, vmax = np.nanpercentile(difference_spectrum, [0,99])
        plt.figure(dpi=100)
#         plt.imshow(difference_spectrum.T, cmap='RdBu', vmin=self.vmin, vmax=self.vmax, origin='lower',aspect='auto',extent=[xas_analysis.mintime,xas_analysis.maxtime,xas_analysis.minccm,xas_analysis.maxccm])
        # Color scale: the call's vmin/vmax, else the object's vmin/vmax, else the data.
        # Passing a separate vmin/vmax to contourf on top of the levels pinned the colors
        # to +-0.1 whatever the levels were, washing out auto-scaled plots.
        if vmin is None and vmax is None:
            vmin, vmax = self.vmin, self.vmax
        if vmin is None and vmax is None:
            vmax = np.nanmax(np.abs(difference_spectrum))
            vmin = -vmax
        elif vmin is None:
            vmin = -vmax
        elif vmax is None:
            vmax = -vmin
        contlevels = np.linspace(vmin*0.5, vmax*0.5, 20)
        
        plt.contourf(_first_attr(xas_analysis, 'energy_bins', 'ccm_bins'), xas_analysis.time_bins, difference_spectrum, contlevels, cmap = 'RdBu',extend="max")
        plt.colorbar()
        plt.xlabel('Energy (keV)')
        plt.ylabel('Time (ps)')
        
#     def plot_2d_difference_spectrum_real_axes(self,xas_analysis):
#         laser_on_spectrum=xas_analysis.summed_laser_on/xas_analysis.summed_norm_on
#         laser_off_spectrum=np.divide(np.nansum(xas_analysis.summed_laser_off,axis=0),np.nansum(xas_analysis.summed_norm_off,axis=0))
#         difference_spectrum=laser_on_spectrum-laser_off_spectrum
#         vmin, vmax = np.percentile(difference_spectrum, [0,99])
#         plt.figure(dpi=100)
#         plt.imshow(difference_spectrum.T, cmap='RdBu', vmin=self.vmin, vmax=self.vmax, origin='lower',aspect='auto',extent=[xas_analysis.mintime,xas_analysis.maxtime,xas_analysis.minccm,xas_analysis.maxccm])
#         plt.contourf(
#         plt.colorbar()
#         plt.xlabel('Time (ps)')
#         plt.ylabel('Energy (keV)')
#         setattr(xas_analysis,'difference_spectrum',difference_spectrum)

    def plot_1d_difference_time(self, xas_analysis):
        laser_on = xas_analysis.summed_laser_on/xas_analysis.summed_norm_on
        laser_off = xas_analysis.summed_laser_off/xas_analysis.summed_norm_off
        
        difference = laser_on - laser_off
        setattr(xas_analysis, 'difference_trace', difference)
        plt.figure(dpi=100)
        plt.plot(xas_analysis.time_bins, difference)
        plt.xlabel('Time (ps)')
        plt.ylabel(r'$\Delta XAS$')
        
    def plot_1d_difference_spectrum(self, xas_analysis):
        laser_on = xas_analysis.summed_laser_on/xas_analysis.summed_norm_on
        laser_off = xas_analysis.summed_laser_off/xas_analysis.summed_norm_off
        
        difference = laser_on - laser_off
        setattr(xas_analysis, 'difference_trace', difference)
        plt.figure(dpi=100)
        plt.plot(_first_attr(xas_analysis, 'energy_bins', 'ccm_bins'), difference)
        plt.xlabel('Energy (keV)')
        plt.ylabel(r'$\Delta XAS$')
