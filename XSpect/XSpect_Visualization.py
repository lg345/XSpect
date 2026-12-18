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
    """
    Report whether scipy.interpolate.interp2d can still be used.

    SciPy 1.14 removed interp2d; the name still imports but raises when
    called. A tiny 2x2 interpolant is constructed to find out which case
    applies. Used by ``XASVisualization.combine_spectra`` to decide whether
    per-run interpolation onto a common energy axis is possible.

    Returns
    -------
    bool
        True if interp2d works, False if constructing one raises.
    """
    # interp2d was removed in SciPy 1.14; the name still imports but raises on use
    try:
        interp2d([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]])
        return True
    except Exception:
        return False

class SpectroscopyVisualization:                
    """
    Base class for matplotlib plots of reduced spectroscopy data.

    Holds plotting helpers shared by the XES and XAS subclasses. The
    methods draw into the current pyplot state (most open a new figure)
    and are meant for interactive use in notebooks; nothing is returned
    and figures are not saved. Spectra are read from run or analysis
    objects by attribute name, i.e. the keys written by the
    XSpect_Controller batch classes such as ``epix_ROI_1_summed``.

    The helper ``make_energy_axis`` expects ``self.summed_xes`` (detector
    pixels along its first dimension) and writes the pixel-to-energy axis,
    reversed and in eV, to ``self.energy``.
    """
    def __init__(self):
        """
        Create the visualization object; no attributes are set here.

        Subclasses set the color-scale limits ``vmin`` and ``vmax`` used by
        their 2D difference plots.
        """
        pass
    def plot_2d_spectrum(self,run,detector_key):
        """
        Show a 2D reduced spectrum from a run as an image.

        Reads ``getattr(run, detector_key)`` and draws it with ``imshow`` in a
        new figure (``origin='lower'``, ``aspect='auto'``), with the color
        limits set to the 1st and 99th percentiles of the data. Axes are in
        array-index units, no colorbar or labels are added, and nothing is
        stored. ``np.percentile`` is used, so an array containing NaN gives
        NaN color limits.

        Parameters
        ----------
        run : object
            Run (or analysis) object holding the spectrum as an attribute.
        detector_key : str
            Attribute name of the 2D array to display, e.g. a time-binned ROI.
        """
        spectrum= getattr(run, detector_key)
        vmin, vmax = np.percentile(spectrum, [1,99])
        fig,ax=plt.subplots(1,1)
        im=ax.imshow(spectrum, vmin=vmin, vmax=vmax, origin='lower',aspect='auto')
    
    def plot_2d_difference_spectrum(self,run,detector_keys):
        """
        Image the difference of two 2D spectra stored on a run.

        Computes ``getattr(run, detector_keys[0]) - getattr(run,
        detector_keys[1])`` and draws it with ``imshow`` in a new figure
        (``origin='lower'``, ``aspect='auto'``), with color limits at the 1st
        and 99th percentiles of the difference. The difference array is also
        written back to ``run.difference_spectrum``. No colorbar or axis
        labels are added; axes are in array-index units.

        Parameters
        ----------
        run : object
            Run (or analysis) object holding both spectra as attributes.
        detector_keys : sequence of str
            Two attribute names; the second is subtracted from the first
            (conventionally laser on minus laser off).
        """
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
    """
    Plots for X-ray emission spectroscopy (XES) runs and batches.

    Works on the per-run arrays produced by the XES batch controllers,
    laid out as (time bins, detector pixels) for pump-probe data, plus
    the pixel-to-energy axis written by ``XESAnalysis.make_energy_axis``.
    That axis is named ``<roi>_energy`` (e.g. ``epix_ROI_1_energy``) by
    ``XESBatchAnalysisRotation`` and the RIXS controllers, which pass
    ``name=roi``, and ``kbeta_energy`` (the ``XESAnalysis`` default
    ``xes_line``) by ``XESBatchAnalysis``; ``plot_1d_XES`` only looks up
    the ``<run.xes_line>_energy`` form.

    Pump-probe workflow: ``combine_spectra`` sums the laser-on and
    laser-off arrays over ``xes_analysis.analyzed_runs`` and
    row-normalizes them, ``plot_2d_difference_spectrum`` images on minus
    off against time-bin and pixel index (the axes are only labeled as
    time and energy), and ``laser_off_check`` and ``diff_slice`` are
    diagnostics for the laser-off stability and for slices of the
    normalized difference with error bands.

    Static workflow: ``combine_static_spectra`` sums one key into
    ``self.summed_xes``, ``make_energy_axis`` builds ``self.energy`` from
    the crystal geometry, and once an externally computed background
    subtraction has been assigned to ``self.background_subtracted`` the
    ``normalize_spectrum`` and ``normalize_peak`` helpers scale it.

    Attributes
    ----------
    vmin, vmax : float
        Color limits of the 2D difference map (default -0.1 and 0.1, in
        units of the row-normalized difference).
    """
    def __init__(self):
        """
        Set the default color limits for the 2D difference map.

        Sets ``self.vmin = -0.1`` and ``self.vmax = 0.1``; these are the fixed
        ``imshow`` limits used by ``plot_2d_difference_spectrum`` and are in
        units of the row-normalized laser-on minus laser-off difference.
        """
        self.vmin=-0.1
        self.vmax=0.1
        pass
    def plot_1d_XES(self, run, detector_key, target_key, low=-np.inf,high=np.inf,axis=0):
        """
        Plot a spectrum averaged over a slice of a binned axis versus energy.

        ``getattr(run, target_key)`` is the binned axis (for example
        ``time_bins``) and ``getattr(run, detector_key)`` the matching 2D
        array with that axis first and detector pixels second. The bins
        nearest to ``low`` and ``high`` are located with ``argmin``, the rows
        ``idxlow:idxhigh`` (upper bin excluded) are averaged with ``nanmean``
        along ``axis``, and the result is plotted against
        ``run.<xes_line>_energy`` on the current axes (no new figure is
        opened). The cut is also stored as ``run.current_cut``.

        The run must carry ``run.xes_line`` (e.g. ``'kbeta'``; AttributeError
        otherwise) and the matching ``<xes_line>_energy`` axis (ValueError
        otherwise). No controller sets ``xes_line`` on a run (the batch
        classes keep it on themselves), so assign it on the run first, and
        only ``XESBatchAnalysis`` writes ``kbeta_energy``;
        ``XESBatchAnalysisRotation`` and the RIXS controllers name the axis
        ``<roi>_energy`` (e.g. ``epix_ROI_1_energy``), which this method does
        not look up. With the default infinite bounds both nearest-bin
        indices resolve to 0, so the slice is empty and the cut is all NaN;
        pass finite ``low`` and ``high`` in the units of the target axis.

        Parameters
        ----------
        run : object
            Run object holding the binned array, the target axis and the
            energy axis.
        detector_key : str
            Attribute name of the 2D (target bins, pixels) array.
        target_key : str
            Attribute name of the 1D axis the first dimension is binned on.
        low, high : float, optional
            Bounds on the target axis selecting the rows to average
            (default -inf and inf, which select nothing; see above).
        axis : int, optional
            Axis of the selected block that is averaged (default 0, over the
            target bins, giving one value per pixel).
        """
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
        """
        Sum laser-on and laser-off XES arrays over all analyzed runs.

        Reads ``xes_laser_key`` (laser on) and ``xes_key`` (laser off) from
        every run in ``xes_analysis.analyzed_runs`` and accumulates them into
        ``self.summed_laser_on`` and ``self.summed_laser_off`` (arrays laid
        out as (time bins, pixels); NaNs propagate through the sum). Each sum
        is then row-normalized with ``XESAnalysis.normalize_xes`` applied to
        this object, which divides every time bin by its summed intensity
        over pixels ``0:-1`` (the ``normalize_xes`` default, which leaves out
        the last pixel) and writes ``self.summed_laser_on_normalized`` and
        ``self.summed_laser_off_normalized``. Both normalized arrays are then
        copied onto ``xes_analysis`` under the same names, which is where
        ``plot_2d_difference_spectrum`` reads them.

        Parameters
        ----------
        xes_analysis : object
            Batch controller with an ``analyzed_runs`` list; receives
            ``summed_laser_on_normalized`` and ``summed_laser_off_normalized``.
        xes_key : str
            Run attribute holding the laser-off (X-ray only) time-binned
            array.
        xes_laser_key : str
            Run attribute holding the laser-on time-binned array.
        dark_cutoff : int, optional
            If given, the normalized laser-off reference is replaced by the
            mean over the first ``dark_cutoff`` time bins of the average of
            the normalized laser-on and laser-off spectra, tiled over all time
            bins, so every time bin is compared with the same pre-time-zero
            dark. A warning that the dark uses all shots below that time index
            is printed.
        sub_mode : str, optional
            ``'avg_all_laser_off'`` prints 'in sub mode' and overrides the two
            arrays stored on ``xes_analysis``: laser on is divided row by row
            by its full pixel sum, and laser off is summed over all time bins,
            tiled, and scaled so its total matches the normalized laser-on
            total. The ``self.*_normalized`` attributes keep the values
            computed above.
        """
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
        """
        Sum one static XES array over the analyzed runs into ``summed_xes``.

        Reads ``getattr(run, xes_key)`` for every run in
        ``xes_analysis.analyzed_runs`` and adds it to a zero array shaped
        like the first run's; any run whose array contains a NaN is skipped
        entirely. The result is stored on this object as ``self.summed_xes``
        (which ``make_energy_axis`` uses for the pixel count) and nothing is
        written to ``xes_analysis``.

        Parameters
        ----------
        xes_analysis : object
            Batch controller with an ``analyzed_runs`` list.
        xes_key : str
            Run attribute to sum, e.g. ``'epix_ROI_1_summed'``.
        """
        xes=getattr(xes_analysis.analyzed_runs[0],xes_key)     
        summed_laser_off=np.zeros_like(xes)       
        for run in xes_analysis.analyzed_runs: 
            current_xes=getattr(run,xes_key)
            if not np.isnan(current_xes).any():
                summed_laser_off+=current_xes
        self.summed_xes=summed_laser_off


           
    def plot_2d_difference_spectrum(self,xes_analysis):
        """
        Image the normalized laser-on minus laser-off XES map.

        Subtracts ``xes_analysis.summed_laser_off_normalized`` from
        ``xes_analysis.summed_laser_on_normalized`` (as set by
        ``combine_spectra``), stores the result on both ``self`` and
        ``xes_analysis`` as ``difference_spectrum``, and draws its transpose
        with ``imshow`` in a new figure (``cmap='RdBu'``, ``origin='lower'``,
        ``aspect='auto'``, colorbar) using the fixed limits ``self.vmin`` and
        ``self.vmax``. Time bins run along x and detector pixels along y.

        The axis labels read 'Time (ps)' and 'Energy (keV)', but no extent is
        passed, so the ticks are time-bin and pixel indices; the
        ``kbeta_energy`` axis is looked up on the first run but not used.

        Parameters
        ----------
        xes_analysis : object
            Batch controller carrying the two normalized arrays, laid out as
            (time bins, pixels).
        """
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
        """
        Plot laser-off spectra and totals per analyzed run as a stability check.

        For every run in ``xes_analysis.analyzed_runs`` the array under
        ``key_laser_off`` is summed over its first axis (time bins) to give a
        spectrum versus pixel, and over all elements to give the total
        laser-off intensity. The spectra divided by their totals are stored
        as ``xes_analysis.all_runs_laser_off_normalized`` with shape
        (analyzed runs, pixels).

        A 7x7 inch figure with two panels is drawn: the top panel shows the
        total-normalized spectrum versus pixel for each position in
        ``indices_to_plot``, labeled with that position and its total; the
        bottom panel shows the total laser-off intensity against the position
        in ``analyzed_runs`` (one point per shot batch).

        Parameters
        ----------
        xes_analysis : object
            Batch controller with an ``analyzed_runs`` list.
        key_laser_off : str
            Run attribute holding the laser-off (time bins, pixels) array.
        indices_to_plot : list of int, optional
            Positions in ``analyzed_runs`` (not run numbers) to draw in the
            top panel (default ``[0]``).
        x_lims : tuple of float, optional
            Pixel limits passed to ``plt.xlim`` for the top panel.
        """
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
        """
        Plot slices of the normalized XES difference with 3-sigma error bands.

        Reads ``diff_key``, ``off_key`` and ``err_key`` from
        ``analysis_object``; the defaults are the ROI 1 keys written by
        ``XESAnalysis.combine_runs``, all laid out as (time bins, pixels). A
        line naming the plot type and keys is printed. Figure titles list
        ``analysis_object.runs`` and time labels come from
        ``analysis_object.time_bins`` (ps). A band of plus or minus three
        times the error is drawn around every trace.

        ``plot='Energy'``: a new figure with the difference versus pixel for
        each time-bin index in ``indices`` (upper two thirds) and the first
        time bin of the laser-off spectrum versus pixel below.

        ``plot='Time'``: a new figure with the difference versus time. If
        ``indices`` is a list of ints, one trace per pixel column is drawn.
        If it is a list of ``[start, stop]`` lists, each pixel range is summed
        with ``nansum``, scaled by ``1 / trapezoid(y)`` (area over the time
        index), and its error propagated in quadrature and scaled the same
        way. The mode is decided from the first element with
        ``type(...) is int`` or ``is list``, so an empty list raises
        IndexError and numpy integers (e.g. from ``np.arange``) or tuples
        leave the figure empty. Any other ``plot`` value draws nothing.

        Parameters
        ----------
        analysis_object : object
            Batch controller (or combined result) holding the three arrays
            plus ``time_bins`` and ``runs``.
        diff_key, off_key, err_key : str, optional
            Attribute names of the normalized difference, the normalized
            laser-off spectrum and the difference uncertainty (``_std`` key).
        plot : {'Energy', 'Time'}, optional
            Slice direction (default ``'Energy'``).
        indices : list, optional
            Time-bin indices (``'Energy'``), or Python-int pixel indices or
            ``[start, stop]`` pixel ranges (``'Time'``). The default ``[]``
            draws no difference traces.
        xlims : tuple of float, optional
            Limits passed to ``plt.xlim`` (pixels or ps).
        figure_size : tuple of float, optional
            Figure size in inches (default ``(6, 8)``).
        """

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

def _runs_share_energy_axis(runs):
    """True when every run carries the same energy axis (energy_bins, or the pre-rename ccm_bins)."""
    bins = [getattr(run, 'energy_bins', getattr(run, 'ccm_bins', None)) for run in runs]
    if not bins or bins[0] is None:
        return False
    return all(b is not None and np.shape(b) == np.shape(bins[0]) and np.array_equal(b, bins[0]) for b in bins)


def _first_attr(obj, *names):
    """
    Return the first attribute of ``obj`` found among ``names``.

    Used to accept both the current and the pre-rename attribute names
    (the legacy controller renamed ``ccm`` to ``energy`` in xcs101632226),
    so analysis objects and pickles made before the rename still plot,
    e.g. ``_first_attr(xas, 'energy_bins', 'ccm_bins')``.

    Parameters
    ----------
    obj : object
        Object to look the attributes up on.
    *names : str
        Candidate attribute names, tried in order.

    Returns
    -------
    object
        The value of the first attribute that exists.

    Raises
    ------
    AttributeError
        If none of the names is present; the message lists the names and
        the type of ``obj``.
    """
    # the legacy controller renamed ccm -> energy (xcs101632226); accept either so
    # analysis objects and pickles from before the rename still plot
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    raise AttributeError('none of %s found on %s' % (names, type(obj).__name__))

class XASVisualization(SpectroscopyVisualization):
    """
    Plots for pump-probe X-ray absorption spectroscopy (XAS) batches.

    Works on the time- and energy-binned arrays written by the XAS batch
    controllers onto each run in ``xas_analysis.analyzed_runs``, laid out
    as (time bins, energy bins) for 2D data or 1D along either axis. The
    detector (``epix_*``) and normalization (``ipm_*``) keys are kept
    separate by the controllers, so the absorption signal is formed here
    as detector divided by normalization.

    ``combine_spectra`` sums the four arrays over the runs onto
    ``xas_analysis``; ``plot_2d_difference_spectrum`` draws the laser-on
    minus pooled laser-off map as filled contours over the energy and
    time axes; ``plot_1d_difference_time`` and
    ``plot_1d_difference_spectrum`` draw 1D differences. Energy axes are
    read as ``energy_bins`` or, for objects made before the ccm-to-energy
    rename, ``ccm_bins``.

    Attributes
    ----------
    vmin, vmax : float or None
        Color limits for the 2D difference map. Both ``None`` (the
        default) scales each plot symmetrically to its own data; set one
        or both to pin the scale (a single limit is mirrored about zero).
    """
    def __init__(self):
        """
        Set the color limits for the 2D difference map to autoscale.

        Sets ``self.vmin = None`` and ``self.vmax = None``, so each
        ``plot_2d_difference_spectrum`` call is scaled symmetrically to the
        largest absolute value of its own difference unless limits are passed
        to the call or assigned here afterwards (a single limit is mirrored
        about zero).
        """
        # None: each 2D difference plot is scaled to its own data; set both to pin the scale
        self.vmin=None
        self.vmax=None
        pass
    def plot_XAS(self,run,detector_key,ccm_key):
        """
        Plot a detector array against an energy (ccm) array from one run.

        Draws ``plt.plot(getattr(run, ccm_key), getattr(run, detector_key))``
        on the current axes; no figure, labels or normalization are added and
        nothing is stored.

        Parameters
        ----------
        run : object
            Run object holding both arrays.
        detector_key : str
            Attribute name of the y values, e.g. an energy-binned detector
            sum.
        ccm_key : str
            Attribute name of the x values, e.g. the monochromator energy
            bins.
        """
        det=getattr(run,detector_key)
        ccm=getattr(run,ccm_key)
        plt.plot(ccm,det)
    


    def combine_spectra(self, xas_analysis, xas_laser_key, xas_key, norm_laser_key, norm_key, interpolate=False):
        """
        Sum the laser-on/off detector and normalization arrays over runs.

        Reads the four keys from every run in ``xas_analysis.analyzed_runs``
        and writes the sums to ``xas_analysis.summed_laser_on``,
        ``summed_laser_off``, ``summed_norm_on`` and ``summed_norm_off``
        (zero-initialized from the first run's arrays, so all runs must share
        one shape unless interpolating). Nothing is stored on ``self``.

        If the first run carries a per-run energy axis (``energies`` or
        ``ccm_energies``) it is copied to ``xas_analysis.energy_bins``,
        overwriting any existing value; otherwise the analysis object's
        ``energy_bins`` (or ``ccm_bins``) serves as the interpolation target.

        With ``interpolate=True`` every run after the first is resampled onto
        that axis with ``scipy.interpolate.interp2d`` over (energy, time
        index), zero outside the run's range, before being added; the time
        index is ``arange`` over the first run's rows. The current controllers
        do not write per-run ``energies`` and SciPy 1.14 removed ``interp2d``;
        if either is missing a message is printed (noting whether the runs'
        ``energy_bins`` agree) and the runs are summed directly instead.

        Parameters
        ----------
        xas_analysis : object
            Batch controller with an ``analyzed_runs`` list; receives the four
            ``summed_*`` arrays and possibly ``energy_bins``.
        xas_laser_key : str
            Run attribute of the laser-on detector array (the laser-on key
            comes first here, unlike ``XESVisualization.combine_spectra``).
        xas_key : str
            Run attribute of the laser-off (X-ray only) detector array.
        norm_laser_key : str
            Run attribute of the laser-on normalization (ipm) array.
        norm_key : str
            Run attribute of the laser-off normalization (ipm) array.
        interpolate : bool, optional
            Resample runs onto a common energy axis before summing (default
            False); falls back to direct summation as described above.
        """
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
                reason = 'no per-run energies' if any(axis is None for axis in axes) else 'SciPy has no interp2d'
                if not _runs_share_energy_axis(xas_analysis.analyzed_runs):
                    raise ValueError('combine_spectra: interpolation is unavailable (%s) and the runs were not '
                                     'binned onto one energy axis, so their spectra cannot be summed. Set '
                                     'energy_bins on the controller and reprocess the runs.' % reason)
                print('combine_spectra: interpolation unavailable (%s); the runs share one energy axis and '
                      'are summed directly.' % reason)
                interpolate = False
        elif not _runs_share_energy_axis(xas_analysis.analyzed_runs):
            print('combine_spectra: WARNING the runs do not share one energy axis; summing them bin by bin '
                  'adds unrelated energies. Set energy_bins on the controller and reprocess.')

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
        """
        Contour the laser-on minus pooled laser-off XAS difference map.

        Laser on is ``xas_analysis.summed_laser_on / summed_norm_on``, one
        normalized spectrum per time bin, shape (time bins, energy bins).
        Laser off is pooled over time first, ``nansum(summed_laser_off,
        axis=0) / nansum(summed_norm_off, axis=0)``, giving a single 1D
        spectrum of shape (energy bins,) that is subtracted from every time
        bin. The results are stored as ``self.laser_on``, ``self.laser_off``
        and ``self.difference_spectrum``, and on ``xas_analysis`` as
        ``laser_on_spectrum``, ``laser_off_spectrum`` and
        ``difference_spectrum`` (the difference is shaped like laser on).

        A new figure draws ``contourf`` of the difference over
        ``xas_analysis.energy_bins`` (or ``ccm_bins``) on x and
        ``xas_analysis.time_bins`` on y with 20 levels from ``0.5*vmin`` to
        ``0.5*vmax``, ``cmap='RdBu'``, ``extend='max'`` and a colorbar; the
        labels read 'Energy (keV)' and 'Time (ps)'. Only the top of the scale
        is extended, so values above ``0.5*vmax`` take the top color while
        values below ``0.5*vmin`` are left unfilled. The limits are the
        call's ``vmin``/``vmax`` if either is given, else
        ``self.vmin``/``self.vmax``, else symmetric about zero at the largest
        absolute difference; a single limit is mirrored about zero.

        Parameters
        ----------
        xas_analysis : object
            Batch controller holding the four ``summed_*`` arrays from
            ``combine_spectra`` plus ``time_bins`` and ``energy_bins`` (or
            ``ccm_bins``).
        vmin, vmax : float, optional
            Color limits for this call; override ``self.vmin``/``self.vmax``.
        alldarks : bool, optional
            Average a 2D laser-off reference over time bins before
            subtracting. The reference is already pooled above, so this only
            has an effect if a per-time-bin dark ever reaches this point; with
            the current pipeline it changes nothing (default False).
        """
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
        """
        Plot the laser-on minus laser-off XAS signal against time delay.

        Forms ``summed_laser_on / summed_norm_on`` and
        ``summed_laser_off / summed_norm_off`` from ``xas_analysis`` element
        by element (no pooling over time), subtracts them, stores the result
        as ``xas_analysis.difference_trace`` and plots it against
        ``xas_analysis.time_bins`` in a new figure labeled 'Time (ps)' and
        'Delta XAS'. Meant for arrays binned in time only (one value per time
        bin), as written by the 1D-time XAS controller and summed with
        ``combine_spectra``.

        Parameters
        ----------
        xas_analysis : object
            Batch controller holding the four ``summed_*`` arrays and
            ``time_bins``.
        """
        laser_on = xas_analysis.summed_laser_on/xas_analysis.summed_norm_on
        laser_off = xas_analysis.summed_laser_off/xas_analysis.summed_norm_off
        
        difference = laser_on - laser_off
        setattr(xas_analysis, 'difference_trace', difference)
        plt.figure(dpi=100)
        plt.plot(xas_analysis.time_bins, difference)
        plt.xlabel('Time (ps)')
        plt.ylabel(r'$\Delta XAS$')
        
    def plot_1d_difference_spectrum(self, xas_analysis):
        """
        Plot the laser-on minus laser-off XAS signal against energy.

        Forms ``summed_laser_on / summed_norm_on`` and
        ``summed_laser_off / summed_norm_off`` from ``xas_analysis`` element
        by element, subtracts them, stores the result as
        ``xas_analysis.difference_trace`` (the same key
        ``plot_1d_difference_time`` writes) and plots it against
        ``xas_analysis.energy_bins`` (or ``ccm_bins``) in a new figure
        labeled 'Energy (keV)' and 'Delta XAS'. Meant for arrays binned in
        energy only (one value per energy bin).

        Parameters
        ----------
        xas_analysis : object
            Batch controller holding the four ``summed_*`` arrays and
            ``energy_bins`` or ``ccm_bins``.
        """
        laser_on = xas_analysis.summed_laser_on/xas_analysis.summed_norm_on
        laser_off = xas_analysis.summed_laser_off/xas_analysis.summed_norm_off
        
        difference = laser_on - laser_off
        setattr(xas_analysis, 'difference_trace', difference)
        plt.figure(dpi=100)
        plt.plot(_first_attr(xas_analysis, 'energy_bins', 'ccm_bins'), difference)
        plt.xlabel('Energy (keV)')
        plt.ylabel(r'$\Delta XAS$')
