import numpy as np
import scipy
import matplotlib.pyplot as plt
import time
#import psana as ps

width = 1.5
length = 5

plt.rcParams['figure.figsize'] = (7.5, 4.5)
plt.rcParams['font.size'] = 12
plt.rcParams['xtick.major.width'] = width
plt.rcParams['ytick.major.width'] = width
plt.rcParams['xtick.major.size'] = length
plt.rcParams['ytick.major.size'] = length
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

class plotting:
    """
    Empty placeholder class.

    Defines only a no-op `__init__`, holds no state and is not referenced
    anywhere in the package; `post_analysis` inherits from
    `analysis_functions` instead. The `plotting` class in
    XSpect_Diagnostics is a separate definition with its own methods and
    is unrelated to this one.
    """
    def __init__(self):
        """
        Create an empty instance.

        Sets no attributes.
        """
        pass
    
class analysis_functions:
    """
    Stateless building blocks for kinetic modeling of pump-probe traces.

    Provides exponential decays, Heaviside-gated exponentials, Gaussian
    instrument response functions (IRFs), their numerical and analytical
    convolutions, and a first-order rate-matrix solver (`kmatsolver`). No
    method reads or writes instance attributes; the only side effects are
    the rate-matrix printout of `kmatsolver` (on by default) and the error
    message `irfconv_ana` prints for a negative width. The time axis `x`,
    `center` and `sigma` share one unit (ps in practice) and rate constants
    are in the inverse unit. `x` should be a 1-D ndarray: `expfunc`,
    `expfunc_heaviside`, the Gaussians and `irfconv_ana` do arithmetic on
    it directly and raise TypeError for a list. Base class of
    `post_analysis`.
    """
    def __init__(self):
        """
        Create an instance.

        Sets no attributes; the methods use only their arguments.
        """
        pass
    
    def expfunc(self, x, k, amp = [], x0 = 0):
        """
        Evaluate exponential decays exp(-|k_i| (x - x0)), one column per rate.

        Parameters
        ----------
        x : ndarray, 1-D
            Points at which to evaluate the decays (time). A list raises
            TypeError.
        k : float or list of float
            Rate constant(s), in the inverse unit of `x`. Each value is replaced
            by its absolute value, so the result is always a decay. A scalar is
            wrapped in a list. An ndarray is not unpacked but wrapped as a
            single element, which raises a broadcasting ValueError for more
            than one rate; pass a list instead.
        amp : list, optional
            Accepted but ignored.
        x0 : float, optional
            Offset of the decay (default 0).

        Returns
        -------
        ndarray, shape (len(x), len(k))
            Column i is exp(-|k_i| (x - x0)). There is no Heaviside gate, so the
            values grow without bound for x < x0; see `expfunc_heaviside`.
        """
        ## returns a vector (or matrix of column vectors, depending on the length of k) containing an exponential decay evalutated over x values x with rate constant(s) k
        if not isinstance(k, list):
            k = [k]
        k = np.abs(k) # always takes positive values and enforces exp decay
        f = np.empty((len(x), len(k)))
        for i in range(len(k)):
            f[:,i] = np.exp(-k[i]*(x-x0))
        return f
    
    def expfunc_heaviside(self, x, k, amp = [], x0 = 0):
        """
        Evaluate Heaviside-gated exponential decays, one column per rate.

        Column i is amp_i * exp(-|k_i| (x - x0)) * H(x - x0), with H = 0 for
        x < x0, 0.5 at x == x0 and 1 for x > x0 (numpy.heaviside with 0.5 at the
        step).

        Parameters
        ----------
        x : ndarray, 1-D
            Points at which to evaluate the decays (time). A list raises
            TypeError.
        k : float, int, list or ndarray
            Rate constant(s), in the inverse unit of `x`. Absolute values are
            used, so the result is always a decay.
        amp : float, int, list or ndarray, optional
            Amplitude of each decay, same length as `k`. Empty (default) means an
            amplitude of 1 for every rate, with the dtype of `k`.
        x0 : float, optional
            Position of the step and start of the decay (default 0).

        Returns
        -------
        ndarray, shape (len(x), len(k))
            Gated decays as column vectors. The array is always real; when `amp`
            is complex (the default `amp` is complex for a complex `k`, which is
            what `kmatsolver` passes in under NumPy 2.5) the values are cast to
            real with a ComplexWarning.
        """
        ## returns a vector (or matrix of column vectors) containing an exponential decay with rate constant(s) k multiplied by the heaviside step function (x < 0, y = 0; x = 0, y = 0.5; x > 0, y = 1) evaluated over x
        if isinstance(k, list):
            k = np.array(k)
        if isinstance(k, float) or isinstance(k, int):
            k = np.array([k])

        if isinstance(amp, list):
            amp = np.array(amp)
        if isinstance(amp, float) or isinstance(amp, int):
            amp = np.array([amp])
        if not amp.size > 0:
            amp = np.ones_like(np.array(k))
            
        
        k = np.abs(k)
        f = np.empty((len(x), len(k)))
        for i in range(len(k)):
            f[:,i] = amp[i]*np.exp(-k[i]*(x-x0))*np.heaviside((x-x0), 0.5) ## h(x) = 0 (x <= 0), h(x) = 1 (x > 0)
        return f
    
    def gaussfunc(self, x, center, sigma):
        """
        Unit-height Gaussian exp(-(x - center)^2 / (2 sigma^2)).

        Parameters
        ----------
        x : ndarray
            Points at which to evaluate the Gaussian (a scalar also works). A
            list raises TypeError.
        center : float
            Position of the peak, in the unit of `x`.
        sigma : float
            Standard deviation, in the unit of `x`. Not checked for zero.

        Returns
        -------
        ndarray
            Same shape as `x`, with a maximum of 1 at `center`.
        """
        return np.exp((-(x - center)**2)/(2*sigma**2))

    def gaussfunc_norm(self, x, center, sigma):
        """
        Area-normalized Gaussian with standard deviation `sigma`.

        Evaluates exp(-(x - center)^2 / (2 sigma^2)) / (sigma sqrt(2 pi)), which
        integrates to 1 over the real line. Used as the IRF kernel in `irfconv`.

        Parameters
        ----------
        x : ndarray
            Points at which to evaluate the Gaussian (a scalar also works). A
            list raises TypeError.
        center : float
            Position of the peak, in the unit of `x`.
        sigma : float
            Standard deviation, in the unit of `x`. Not checked for zero; a
            negative value flips the sign of the result.

        Returns
        -------
        ndarray
            Same shape as `x`.
        """
        return (1/(sigma*np.sqrt(2*np.pi)))*np.exp((-(x - center)**2)/(2*sigma**2))

    def irfconv(self, x, k, center, sigma, amp = []):
        """
        Numerically convolve Heaviside-gated exponentials with a Gaussian IRF.

        The gated decays (step at 0) are evaluated on a fine grid running from
        min(x) to 1.2 * max(x) in steps of one tenth of the smallest spacing in
        `x`, FFT-convolved along the time axis with an area-normalized Gaussian
        centered at `center`, rescaled by the grid spacing, realigned, and
        linearly interpolated back onto `x`. The result is a decay whose onset
        sits at `center` and is broadened by the IRF. For sigma == 0 the kernel
        is a unit impulse at the grid point nearest `center` (no spacing
        factor), which simply shifts the onset to `center`.

        The realignment uses the number of grid points below zero, so `x` is
        expected to start at a negative time and extend past zero. `sigma` is
        not validated; a negative value flips the sign of the kernel.

        Parameters
        ----------
        x : array_like, 1-D
            Time axis on which the result is returned.
        k : float, int, list or ndarray
            Rate constant(s), in the inverse unit of `x`. Absolute values are
            used by `expfunc_heaviside`.
        center : float
            Time zero (center of the Gaussian IRF), in the unit of `x`.
        sigma : float
            Standard deviation of the IRF, in the unit of `x`.
        amp : float, int, list or ndarray, optional
            Amplitude per rate constant; default 1 for each.

        Returns
        -------
        ndarray, shape (len(x), len(k))
            IRF-convolved decays as column vectors.
        """
        
        ## numerical convolution between heaviside*exponential and gaussian IRF
        
        if isinstance(k, list):
            k = np.array(k)
        if isinstance(k, float) or isinstance(k, int):
            k = np.array([k])

        if isinstance(amp, list):
            amp = np.array(amp)
        if isinstance(amp, float) or isinstance(amp, int):
            amp = np.array([amp])
        if not amp.size > 0:
            amp = np.ones_like(np.array(k))

        dx = min(np.diff(x))
        conv_xgrid = np.arange(min(x), max(x)*1.2, dx/10)
        cdx = min(np.diff(conv_xgrid))

        expmat = self.expfunc_heaviside(conv_xgrid, k, amp)
        gaussmat = np.empty_like(expmat)

        ## for fftconvolve, we need expmat and gaussmat to have same dimensions

        if sigma == 0:
            ## if linewidth is given as 0, then convolve with a delta fxn (normalization factor cdx set to 1)
            for i in range(len(k)):
                gaussmat[:,i] = scipy.signal.unit_impulse(gaussmat[:,i].shape, idx = np.argmin(abs(conv_xgrid-center)))
            cdx = 1
        else:
            for i in range(len(k)):
                gaussmat[:,i] = self.gaussfunc_norm(conv_xgrid, center, sigma)
    #     elif sigma < 0:
    #         print('Error: cannot have negative width parameter')
    #         print('Using absolute value of given input')
    #         for i in range(len(k)):
    #             gaussmat[:,i] = gaussfunc_norm(conv_xgrid, center, np.abs(sigma))

        pre0 = conv_xgrid[conv_xgrid < 0].size

        conv_vec = scipy.signal.fftconvolve(expmat, gaussmat, axes = 0)
        C = conv_vec[pre0:(len(conv_xgrid)+pre0)]*cdx

        C_interp = scipy.interpolate.interp1d(conv_xgrid, C, axis = 0)(x)

        return C_interp
    
    def irfconv_ana(self, x, k, center, sigma, amp = []):
        """
        Analytically convolve Heaviside-gated exponentials with a Gaussian IRF.

        For sigma > 0, column i is

            (amp_i / 2) exp(-k_i (x - center)) exp((k_i sigma)^2 / 2)
                * (1 + erf((x - center - k_i sigma^2) / (sqrt(2) sigma))),

        the closed form of exp(-k_i t) H(t) convolved with a unit-area Gaussian
        of width `sigma` centered at `center`. For sigma == 0 this falls back to
        `expfunc_heaviside(x, k, amp, x0=center)`. For sigma < 0 an error message
        is printed and None is returned.

        Parameters
        ----------
        x : ndarray, 1-D
            Time axis. A list raises TypeError.
        k : float, int, list or ndarray
            Rate constant(s), in the inverse unit of `x`; absolute values are
            used.
        center : float
            Time zero (center of the IRF), in the unit of `x`.
        sigma : float
            Standard deviation of the IRF, in the unit of `x`.
        amp : float, int, list or ndarray, optional
            Amplitude per rate constant; default 1 for each.

        Returns
        -------
        ndarray, shape (len(x), len(k)) or None
            IRF-convolved decays as column vectors. The exponential factors are
            evaluated directly, so large k * sigma or very negative x - center
            can overflow (inf or nan values).
        """
        
        ## returns analytical convolution between heaviside*exponential and gaussian
        
        if isinstance(k, list):
            k = np.array(k)
        if isinstance(k, float) or isinstance(k, int):
            k = np.array([k])

        if isinstance(amp, list):
            amp = np.array(amp)
        if isinstance(amp, float) or isinstance(amp, int):
            amp = np.array([amp])
        if not amp.size > 0:
            amp = np.ones_like(np.array(k))

        k = np.abs(k)
        f = np.empty((len(x), len(k)))

        if sigma > 0:
            for i in range(len(k)):
                a1 = amp[i]/2
                a2 = np.exp(-k[i]*(x-center))
                a3 = np.exp(0.5*(k[i]*sigma)**2)
                a4 = 1 + scipy.special.erf((x - center - k[i]*(sigma**2))/(np.sqrt(2)*sigma))
                f[:,i] = a1*a2*a3*a4
        elif sigma == 0:
            f = self.expfunc_heaviside(x, k, amp = amp, x0 = center)
        else:
            print('Error: IRF linewidth must be positive')
            return
        return f
    
    def kmatsolver(self, kmatrix, x, k, X0, center, sigma, irf_option = 'numerical', printopt = True):
        """
        Solve a first-order kinetic scheme from its rate matrix by eigenanalysis.

        Follows Berberan-Santos and Martinho, J. Chem. Ed. 1990, 67, 375: for
        dX/dt = K X with K built from the rate constants, the populations are a
        linear combination of exponentials in the eigenvalues of K, weighted by
        the eigenvectors and the initial populations. The exponentials are
        evaluated with the chosen IRF treatment and recombined into
        population-versus-time curves.

        Parameters
        ----------
        kmatrix : callable
            Maps the rate-constant array `k` to the (n, n) rate matrix K for n
            species, e.g. ``lambda k: np.array([(-k[0], 0), (k[0], -k[1])])``.
            A 1-D result of length one is promoted to (1, 1).
        x : ndarray, 1-D
            Time axis. A list only works with irf_option='numerical'.
        k : float, int, list or ndarray
            Rate constants passed to `kmatrix`, in the inverse unit of `x`.
        X0 : list or ndarray
            Initial population of each species (length n). With one species the
            weights are inv(V) * X0, otherwise inv(V) @ X0, with V the
            eigenvector matrix.
        center : float
            Time zero (IRF center), in the unit of `x`.
        sigma : float
            IRF standard deviation, in the unit of `x`.
        irf_option : {'numerical', 'analytical', 'none'}, optional
            Use `irfconv` (default), `irfconv_ana`, or `expfunc_heaviside`. With
            'none' the step is placed at x = 0 and `center` and `sigma` are
            ignored. Any other value prints a message and then raises
            UnboundLocalError because no exponentials were evaluated.
        printopt : bool, optional
            Print the rate matrix (default True). Set False inside fitting loops.

        Returns
        -------
        ndarray, shape (len(x), n)
            Column i is the population of species i versus time. The
            exponentials use the absolute values of the eigenvalues, so the
            (negative) eigenvalues of a proper rate matrix give decays. The dtype
            follows `numpy.linalg.eig`: when it returns complex arrays (NumPy 2.5
            always does, even for real eigenvalues) the result is complex with
            zero imaginary parts, and a ComplexWarning is emitted while the
            exponentials are evaluated.
        """
        
        ## Berberan-Santos, M. N. and Martinho, J. M. G. The integration of kinetic rate equations by matrix methods. J. Chem. Ed. 1990, 67, 375
        
        ## For solving a system of rate equations that are purely composed of unimolecular (first-order) steps, the analytical solution always exists and can be found using the rate constant (k) matrix and its eigenvectors/values
        
        ## dX1/dt = k11*X1 + k12*X2
        ## dX2/dt = k21*X1 + k22*X2
        ## 
        ## Recast in matrix form:
        ##
        ## [dX1/dt]    [k11 k12] [X1]
        ## [dX2/dt] =  [k21 k22] [X2]
        ## 
        
        if isinstance(k, list):
            k = np.array(k)
        if isinstance(k, float) or isinstance(k, int):
            k = np.array([k])
        
        ## kmatrix is easiest to define as a lambda function that accepts a list of rate constants and uses that to populate an array (kmat)
        
        kmat = kmatrix(k)

        if kmat.shape == (1,):
            kmat = np.expand_dims(kmat, axis = 1)

        if printopt:
            print('Printing k Matrix:')
            print(kmat)
        
        ## solve eigenvalues/eigenvectors of k matrix; the eigenvalues are the rates and the eigenvectors inform what linear combination of exponentials leads to the solution of the system of equations

        eigval, eigvec = np.linalg.eig(kmat)

        ## a is a set of constants dependent on the eigenvectors and initial amplitudes
        
        if len(X0) == 1:
            a = np.linalg.inv(eigvec)*X0
        elif len(X0) > 1:
            a = np.linalg.inv(eigvec)@X0

        ## evaluate exponential fxns (with or without gaussian IRF convolution) and store as column vectors in v
        
        if irf_option == 'numerical':
            v = self.irfconv(x, eigval, center, sigma)
        elif irf_option == 'analytical':
            v = self.irfconv_ana(x, eigval, center, sigma)
        elif irf_option == 'none':
            v = self.expfunc_heaviside(x, eigval)
        else:
            print('irf_option can only take "numerical", "analytical", or "none"')

        ## Xt is the final concentration matrix
        
        Xt = np.transpose(eigvec@np.transpose(a*v))

        return Xt 
    
class post_analysis(analysis_functions):
    """
    Post-processing toolkit for binned pump-probe spectra.

    Builds on `analysis_functions` and adds three groups of methods:

    * noise and signal-to-noise diagnostics on a completed `BatchAnalysis`
      (`noise_floor`, `snr_window`, `snr_vs_scans`), which read the
      `<roi>_energy` axis of the first analyzed run, `time_bins` (ps) and
      the combined `<roi>_summed_difference_normalized`,
      `<roi>_summed_difference_normalized_std` and
      `<roi>_summed_laser_off_normalized` arrays produced by `combine_runs`;
    * singular value decomposition plotting and rank-truncated filtering of
      a 2-D time-by-energy array (`svdplot`, `svdreconstruct`);
    * target (global kinetic) analysis by variable projection
      (`parse_theta`, `construct_theta`, `read_theta`, `varproj`,
      `targetobjective`, `targetanalysis_run`).

    Instances hold no state; every result is returned, not stored on self.
    """
    def __init__(self):
        """
        Create an instance.

        Sets no attributes and does not call the base-class initializer (which
        also sets none).
        """
        pass

    def _energy_window_indices(self, energy, energy_window):
        """Pixel index bounds for an [low, high] eV window, in increasing-index order."""
        if energy_window is None:
            return 0, len(energy)
        lo = np.argmin(np.abs(energy - energy_window[0]))
        hi = np.argmin(np.abs(energy - energy_window[1]))
        return min(lo, hi), max(lo, hi) + 1

    def noise_floor(self, experiment, roi, t0=0.0, energy_window=None, method='pre_t0',
                    n_resample=20, seed=0, combined=None):
        """
        Estimate the noise floor on the area-normalized pump-probe difference.

        Three methods, which answer slightly different questions:

        'pre_t0'
            RMS of the difference spectrum over the time bins before t0. Those bins
            contain no pump-probe signal by construction, so whatever is there is
            noise - including every systematic that survives normalization. Needs
            enough pre-t0 bins to average over, and a t0 that is not optimistic.
        'split_half'
            Split the shot batches into two halves of matched shot count, normalize
            each half's laser-off spectrum, and difference them. This is a true
            zero-signal measurement that uses the whole delay range rather than just
            the pre-t0 bins, and it picks up batch-to-batch drift. Each half holds
            about half the shots, so its own noise is sqrt(2) larger than the full
            dataset and the difference of two halves is 2x larger - hence the factor
            of 2. Repeated `n_resample` times; the median is reported.
        'analytic'
            The propagated `_summed_difference_normalized_std`, averaged over the
            bins. Statistics only: it knows nothing about drift, and it is the number
            to compare the two empirical estimates against.

        Parameters
        ----------
        experiment : BatchAnalysis
            A completed analysis carrying `time_bins`, `analyzed_runs` and the
            combined `<roi>_summed_*` keys.
        roi : str
            ROI prefix, e.g. 'epix_ROI_1'.
        t0 : float, optional
            Time zero in ps. Bins strictly below this are treated as signal-free.
        energy_window : list of float, optional
            [low, high] in eV to restrict the scalar estimate to. Defaults to the
            full ROI.
        method : {'pre_t0', 'split_half', 'analytic'}
        n_resample : int, optional
            Split-half repeats (default 20).
        seed : int, optional
            Seed for the split-half draws, so the number is reproducible.
        combined : dict, optional
            Output of XESAnalysis.combine_runs(..., store=False) to use instead of
            the attributes on `experiment`. Used by snr_vs_scans.

        Returns
        -------
        dict
            `noise` (scalar RMS over the energy window), `per_energy` (noise vs
            energy, where the method provides it), `energy` and `method`.
        """
        energy = getattr(experiment.analyzed_runs[0], roi + '_energy')
        time_bins = np.asarray(experiment.time_bins)
        lo, hi = self._energy_window_indices(energy, energy_window)

        def fetch(key):
            """
            Look up a combined ROI array by key suffix.

            Parameters
            ----------
            key : str
                Suffix appended to `roi`, e.g. '_summed_difference_normalized'.

            Returns
            -------
            ndarray or None
                ``combined[roi + key]`` when a `combined` dict was given, otherwise
                the attribute ``roi + key`` of `experiment`; None if absent.
            """
            if combined is not None:
                return combined.get(roi + key)
            return getattr(experiment, roi + key, None)

        if method == 'pre_t0':
            difference = fetch('_summed_difference_normalized')
            if difference is None:
                raise ValueError('%s_summed_difference_normalized is missing; run combine_runs first.' % roi)
            # an empty time bin is all NaN and must not count as a pre-t0 measurement
            pre = (time_bins < t0) & np.isfinite(difference).any(axis = 1)
            if np.sum(pre) < 2:
                raise ValueError('Only %d populated time bin(s) below t0=%g ps; the pre-t0 noise floor '
                                 'needs at least 2. Widen mintime or raise t0.' % (np.sum(pre), t0))
            per_energy = np.sqrt(np.nanmean(difference[pre, :]**2, axis = 0))
            noise = float(np.sqrt(np.nanmean(difference[pre, lo:hi]**2)))

        elif method == 'split_half':
            from XSpect.XSpect_Analysis import XESAnalysis
            analysis = XESAnalysis()
            runs = list(experiment.analyzed_runs)
            if len(runs) < 2:
                raise ValueError('split_half needs at least 2 shot batches, got %d.' % len(runs))
            rng = np.random.default_rng(seed)
            estimates = []
            per_energy_draws = []
            for _ in range(n_resample):
                order = rng.permutation(len(runs))
                half = len(runs) // 2
                group_a = [runs[i] for i in order[:half]]
                group_b = [runs[i] for i in order[half:2 * half]]
                a = analysis.combine_runs(experiment, runs=group_a, store=False)
                b = analysis.combine_runs(experiment, runs=group_b, store=False)
                key = roi + '_summed_laser_off_normalized'
                pseudo = a[key] - b[key]
                # Each half carries ~N/2 shots, so var(pseudo) = 4*var(full).
                per_energy_draws.append(np.sqrt(np.nanmean(pseudo**2, axis = 0)) / 2.0)
                estimates.append(np.sqrt(np.nanmean(pseudo[:, lo:hi]**2)) / 2.0)
            per_energy = np.nanmedian(np.vstack(per_energy_draws), axis = 0)
            noise = float(np.nanmedian(estimates))

        elif method == 'analytic':
            std = fetch('_summed_difference_normalized_std')
            if std is None:
                raise ValueError('%s_summed_difference_normalized_std is missing; run combine_runs first.' % roi)
            per_energy = np.sqrt(np.nanmean(std**2, axis = 0))
            noise = float(np.sqrt(np.nanmean(std[:, lo:hi]**2)))

        else:
            raise ValueError("method must be 'pre_t0', 'split_half' or 'analytic'")

        return {'noise': noise, 'per_energy': per_energy, 'energy': energy, 'method': method}

    def snr_window(self, experiment, roi, energy_window, t0=0.0, noise=None, combined=None):
        """
        Signal-to-noise of the kinetic trace integrated over an emission-line window.

        The trace is the difference spectrum summed over the window, matching how the
        kinetic traces are built for plotting. Signal is the mean of the trace after
        t0, noise is the scatter of the trace before t0 unless `noise` is supplied.

        Note that the window-summed *analytic* error is not a reliable denominator
        here: the per-pixel errors inside an emission line are correlated, so adding
        them in quadrature across the window understates the real scatter. The
        empirical pre-t0 (or split-half) noise on the same integral is the number to
        quote.

        Parameters
        ----------
        experiment : BatchAnalysis
            A completed analysis.
        roi : str
            ROI prefix, e.g. 'epix_ROI_1'.
        energy_window : list of float
            [low, high] in eV to integrate over.
        t0 : float, optional
            Time zero in ps.
        noise : float, optional
            Noise on the integrated trace, e.g. from a split-half estimate. Defaults
            to the pre-t0 scatter of the trace.
        combined : dict, optional
            Output of combine_runs(..., store=False) to use instead of the attributes
            on `experiment`.

        Returns
        -------
        dict
            `signal` (mean post-t0 amplitude), `signal_max` (largest |amplitude|),
            `noise`, `snr`, `snr_max` and the `trace` itself.
        """
        energy = getattr(experiment.analyzed_runs[0], roi + '_energy')
        time_bins = np.asarray(experiment.time_bins)
        lo, hi = self._energy_window_indices(energy, energy_window)

        if combined is not None:
            difference = combined.get(roi + '_summed_difference_normalized')
        else:
            difference = getattr(experiment, roi + '_summed_difference_normalized', None)
        if difference is None:
            raise ValueError('%s_summed_difference_normalized is missing; run combine_runs first.' % roi)

        window = difference[:, lo:hi]
        # an empty time bin is all NaN; keep it NaN instead of letting nansum turn it into 0
        trace = np.where(np.isfinite(window).any(axis = 1), np.nansum(window, axis = 1), np.nan)
        populated = np.isfinite(trace)
        post = (time_bins >= t0) & populated
        pre = (time_bins < t0) & populated
        if not post.any():
            raise ValueError('No populated time bin at or after t0=%g ps (time axis %g to %g ps).'
                             % (t0, time_bins.min(), time_bins.max()))

        signal = float(np.nanmean(trace[post]))
        signal_max = float(trace[post][np.nanargmax(np.abs(trace[post]))])

        if noise is None:
            if np.sum(pre) < 2:
                raise ValueError('Only %d populated time bin(s) below t0=%g ps; need at least 2 to measure '
                                 'the pre-t0 noise, or pass noise= explicitly.' % (np.sum(pre), t0))
            # sample standard deviation: the pre-t0 mean comes from the same few points
            noise = float(np.nanstd(trace[pre], ddof = 1))

        return {'signal': signal, 'signal_max': signal_max, 'noise': noise,
                'snr': abs(signal) / noise if noise > 0 else np.nan,
                'snr_max': abs(signal_max) / noise if noise > 0 else np.nan,
                'trace': trace}

    def snr_vs_scans(self, experiment, roi, energy_window, t0=0.0, group_by='batch',
                     average_laser_off=False):
        """
        Noise floor and SNR as a function of how much data is included.

        Combines progressively more shot batches (or runs) and measures the pre-t0
        noise floor and the window SNR at each step. Compare against the returned
        1/sqrt(N) curve: while the noise tracks it, more scans still buy signal to
        noise; once it flattens, a systematic floor has been reached and more scans
        will not help.

        Parameters
        ----------
        experiment : BatchAnalysis
            A completed analysis.
        roi : str
            ROI prefix, e.g. 'epix_ROI_1'.
        energy_window : list of float
            [low, high] in eV for the SNR integral.
        t0 : float, optional
            Time zero in ps.
        group_by : {'batch', 'run'}, optional
            Add one shot batch at a time, or one whole run at a time.
        average_laser_off : bool, optional
            Passed through to combine_runs.

        Returns
        -------
        dict of arrays
            `shots`, `n_batches`, `runs`, `noise`, `noise_analytic`, `signal`, `snr`
            and `noise_sqrtn` (the 1/sqrt(shots) curve anchored on the first point).
        """
        from XSpect.XSpect_Analysis import XESAnalysis
        analysis = XESAnalysis()
        steps = analysis.combine_runs_cumulative(experiment, group_by=group_by,
                                                 average_laser_off=average_laser_off)

        shots, n_batches, runs, noise, noise_analytic, signal, snr = [], [], [], [], [], [], []
        for step in steps:
            floor = self.noise_floor(experiment, roi, t0=t0, energy_window=energy_window,
                                     method='pre_t0', combined=step)
            analytic = self.noise_floor(experiment, roi, t0=t0, energy_window=energy_window,
                                        method='analytic', combined=step)
            metrics = self.snr_window(experiment, roi, energy_window, t0=t0, combined=step)
            shots.append(step['shots'])
            n_batches.append(step['n_batches'])
            runs.append(step['runs'])
            noise.append(floor['noise'])
            noise_analytic.append(analytic['noise'])
            signal.append(metrics['signal'])
            snr.append(metrics['snr'])

        shots = np.array(shots)
        noise = np.array(noise)
        return {'shots': shots,
                'n_batches': np.array(n_batches),
                'runs': runs,
                'noise': noise,
                'noise_analytic': np.array(noise_analytic),
                'signal': np.array(signal),
                'snr': np.array(snr),
                'noise_sqrtn': noise[0] * np.sqrt(shots[0] / shots)}

    def svdplot(self, xval, yval, data, ncomp, figdim=(8,4), xlims = None, results = False):
        """
        Plot the leading singular vectors and singular values of a 2-D dataset.

        Computes ``U, S, V = numpy.linalg.svd(data)`` and draws three panels:
        the first `ncomp` left singular vectors against `xval`, a log-scale
        scree plot of the first `ncomp` singular values, and the first `ncomp`
        right singular vectors (rows of V) against `yval`. Successive vectors
        are offset downward by 1.5 times the largest absolute value among the
        plotted components, and the y ticks are labeled with the component
        number (1-based).

        Parameters
        ----------
        xval : array_like, 1-D
            Axis for the rows of `data` (length data.shape[0]), e.g. time in ps.
        yval : array_like, 1-D
            Axis for the columns of `data` (length data.shape[1]), e.g. energy.
        data : ndarray, shape (len(xval), len(yval))
            Matrix to decompose.
        ncomp : int
            Number of components to plot.
        figdim : tuple of float, optional
            Figure size in inches (default (8, 4)).
        xlims : list of float, optional
            x-limits for the left-singular-vector panel; defaults to the full
            range of `xval`. No limits are applied to the right-vector panel.
        results : bool, optional
            If True, return the decomposition and skip the figure entirely.

        Returns
        -------
        None or tuple of ndarray
            Nothing when plotting; ``(U, S, V)`` from `numpy.linalg.svd` (full
            matrices, V holding the right singular vectors as rows) when
            `results` is True.
        """
        U, S, V = np.linalg.svd(data)

        if results == True:
            return U, S, V

        fig, ax = plt.subplots(ncols = 3, nrows = 1, figsize = figdim)

        offsetU = 0
        offsetbaseU = np.max(np.abs(U[:,0:ncomp])) * 1.5
        offsetV = 0
        offsetbaseV = np.max(np.abs(V[0:ncomp,:])) * 1.5
        offsetlistU = []
        offsetlistV = []
        SVDindex = []

        for ii in range(ncomp):
            SVDindex.append(ii+1)
            ax[0].plot(xval, U[:,ii] + offsetU, linewidth = 2)
            ax[1].scatter(SVDindex[ii], S[ii])
            ax[2].plot(yval, V[ii,:] + offsetV, linewidth = 2)
            offsetlistU.append(offsetU)
            offsetlistV.append(offsetV)
            offsetU -= offsetbaseU
            offsetV -= offsetbaseV

        width = 1.5

        for plot in ax:
            for axis in ['top', 'bottom', 'left', 'right']:
                plot.spines[axis].set_linewidth(width)

        ax[0].set_yticks(offsetlistU)
        ax[0].set_yticklabels(SVDindex)
        ax[0].set_title('Left Singular Vectors')
        if xlims:
            ax[0].set_xlim(xlims)
        else:
            ax[0].set_xlim([min(xval), max(xval)])
        ax[1].set_yscale('log')
        ax[1].set_xlim([min(SVDindex)-1, max(SVDindex)+1])
        ax[1].set_xticks(SVDindex)
        ax[1].set_xticklabels(SVDindex)
        ax[1].set_title('Scree Plot')
        ax[2].set_yticks(offsetlistV)
        ax[2].set_yticklabels(SVDindex)
        ax[2].set_title('Right Singular Vectors')
        #ax[2].set_xlim([min(yval), max(yval)])
        
    def svdreconstruct(self, data, ncomp):
        """
        Rank-truncated SVD reconstruction (filtering) of a 2-D dataset.

        Computes the SVD of `data` and rebuilds it from the first `ncomp`
        components, ``U[:, :ncomp] @ diag(S[:ncomp]) @ V[:ncomp, :]``, which
        discards the lower-ranked (typically noise) components. Prints the
        number of components used.

        Parameters
        ----------
        data : ndarray, 2-D
            Matrix to filter, e.g. a time-by-energy difference spectrum.
        ncomp : int
            Number of singular components to keep.

        Returns
        -------
        ndarray
            Reconstructed matrix with the same shape as `data`.
        """
        U, S, V = np.linalg.svd(data)

        data_reconstruct = U[:,0:ncomp]@np.diag(S[0:ncomp])@V[0:ncomp,:]
        
        print('SVD Reconstruction performed with {} components'.format(ncomp))

        return data_reconstruct
    
    def parse_theta(self, k = [], center = [], sigma = [], amplitudes = []):
        """
        Bundle fit-parameter lists into the dict used to pack and unpack theta.

        Parameters
        ----------
        k : list, optional
            Rate constants (inverse time).
        center : list, optional
            IRF time zero.
        sigma : list, optional
            IRF standard deviation.
        amplitudes : list, optional
            Amplitudes. Carried through `read_theta` but not used by `varproj`
            or `targetanalysis_run`.

        Returns
        -------
        dict
            ``{'k': k, 'center': center, 'sigma': sigma, 'amplitudes': amplitudes}``
            holding the given objects themselves (no copies); the key order
            fixes the layout of the flat parameter vector.
        """
        theta_parser = {'k': k, 'center': center, 'sigma': sigma, 'amplitudes': amplitudes}

        return theta_parser

    def construct_theta(self, theta_parser):
        """
        Flatten a parser dict into the 1-D parameter vector for least_squares.

        Parameters
        ----------
        theta_parser : dict
            Output of `parse_theta`; every value must be a list, since they are
            joined by list concatenation.

        Returns
        -------
        ndarray, 1-D
            The lists concatenated in dict order: k, center, sigma, amplitudes.
        """
        theta = []
        for count, key in enumerate(list(theta_parser.keys())):
            theta = theta + theta_parser[key]
        return np.array(theta)

    def read_theta(self, theta, theta_parser):
        """
        Split a flat parameter vector back into k, center, sigma, amplitudes.

        The block lengths are taken from the lengths of the corresponding
        entries in `theta_parser`, so the layout must match `construct_theta`.

        Parameters
        ----------
        theta : ndarray, 1-D
            Flat parameter vector, e.g. ``res_lsq.x``.
        theta_parser : dict
            Output of `parse_theta` defining how many values each key holds.

        Returns
        -------
        dict
            New `parse_theta` dict whose values are slices (views) of `theta`,
            so modifying them in place also modifies `theta`.
        """

        k_guess = []
        center_guess = []
        sigma_guess = []
        amplitude_guess = []

        nk = len(theta_parser['k'])
        ncenter = len(theta_parser['center'])
        nsigma = len(theta_parser['sigma'])
        namplitudes = len(theta_parser['amplitudes'])

        k_guess = theta[0:nk]
        center_guess = theta[nk:nk+ncenter]
        sigma_guess = theta[nk+ncenter:nk+ncenter+nsigma]
        amplitudes_guess = theta[nk+ncenter+nsigma:nk+ncenter+nsigma+namplitudes]

        parsed = self.parse_theta(k = k_guess, center = center_guess, sigma = sigma_guess, amplitudes = amplitudes_guess)

        return parsed
    
    def varproj(self, kmatrix, x, k, X0, center, sigma, data):
        """
        Variable projection: fit spectra for fixed kinetics by pseudo-inverse.

        Builds the population matrix C with `kmatsolver` (numerical IRF
        convolution, no printing), then solves data ~ C @ Et linearly with the
        Moore-Penrose pseudo-inverse, ``Et = pinv(C) @ data``, and forms the
        model ``SimA = C @ Et``. All three outputs share the dtype of C, so they
        are complex-valued (zero imaginary part) whenever `kmatsolver` returns
        complex arrays, as it does under NumPy 2.5.

        Parameters
        ----------
        kmatrix : callable
            Rate-matrix builder, see `kmatsolver`.
        x : array_like, 1-D
            Time axis of the rows of `data`.
        k : list or ndarray
            Rate constants (inverse time).
        X0 : list or ndarray
            Initial population of each species.
        center : float or length-1 ndarray
            IRF time zero.
        sigma : float or length-1 ndarray
            IRF standard deviation.
        data : ndarray, shape (len(x), n_energy)
            Measured spectra, time along rows.

        Returns
        -------
        C : ndarray, shape (len(x), n_species)
            Population of each species versus time.
        E : ndarray, shape (n_energy, n_species)
            Species-associated spectra, one column per species (transpose of Et).
        SimA : ndarray, shape (len(x), n_energy)
            Model dataset ``C @ Et``.
        """
        C = self.kmatsolver(kmatrix, x, k, X0, center, sigma, printopt = False)

        C_inv = np.linalg.pinv(C)

        Et = C_inv@data

        SimA = C@Et

        return C, np.transpose(Et), SimA

    def targetobjective(self, theta, x, kmatrix, X0, theta_parser, data):
        """
        Residual vector for `scipy.optimize.least_squares` in target analysis.

        Unpacks `theta` with `read_theta`, runs `varproj` with the current k,
        center and sigma (the 'amplitudes' block is ignored and `X0` is held
        fixed), and returns the flattened residual.

        Parameters
        ----------
        theta : ndarray, 1-D
            Flat parameter vector laid out by `construct_theta`.
        x : array_like, 1-D
            Time axis.
        kmatrix : callable
            Rate-matrix builder, see `kmatsolver`.
        X0 : list or ndarray
            Initial populations (not fitted).
        theta_parser : dict
            Layout dict from `parse_theta`.
        data : ndarray, shape (len(x), n_energy)
            Measured spectra.

        Returns
        -------
        ndarray, 1-D
            ``(data - SimA).ravel()``, of length data.size.
        """
        theta_dict = self.read_theta(theta, theta_parser)
        C_guess, DAS, SimA = self.varproj(kmatrix, x, theta_dict['k'], X0, theta_dict['center'], theta_dict['sigma'], data)

        res = data - SimA

        resl = res.ravel()

        return resl

    def targetanalysis_run(self, data, x, kmatrix, k_in, center_in, sigma_in, X0_in, y = [], bounds_dict = None):
        """
        Fit a target kinetic model to time-by-energy data and plot the result.

        Packs `k_in`, `center_in` and `sigma_in` into a parameter vector (no
        amplitude parameters), bounds it, and minimizes `targetobjective` with
        ``scipy.optimize.least_squares(method='trf')``; the spectra are solved
        linearly at every step by `varproj`. Afterwards it prints the fitted
        parameters and the cost, plots the fitted populations against `x` and
        the evolution-associated spectra (EAS) against `y`, and attaches
        Jacobian-based uncertainties to the result.

        Default bounds, one pair per parameter: k in [0, inf), center in
        (-inf, inf), sigma in [0, inf). A custom `bounds_dict` has the form
        ``{'lb': {'k': [...], 'center': [...], 'sigma': [...]}, 'ub': {...}}``;
        its lists are concatenated in the key order of ``bounds_dict['lb']``,
        which must match the k, center, sigma layout.

        The fitted rate constants are sorted into descending order in place
        before `C_fit` and `E_fit` are computed, so those use the sorted
        assignment of rates to `kmatrix` positions, which is not necessarily
        the assignment the optimizer converged to. Because `read_theta` returns
        views, the sort also reorders the k block of ``res_lsq.x`` (and hence
        the centers of ``res_lsq.ci``), while ``res_lsq.se`` and the
        half-widths of ``res_lsq.ci`` keep the optimizer's original parameter
        order.

        When `kmatsolver` returns complex arrays (it does under NumPy 2.5, see
        there), the residuals and hence ``res_lsq.fun``, ``res_lsq.cost``, `se`,
        `ci`, `C_fit` and `E_fit` are complex-valued with zero imaginary parts.

        Parameters
        ----------
        data : ndarray, shape (len(x), n_energy)
            Measured spectra, time along rows.
        x : array_like, 1-D
            Time axis.
        kmatrix : callable
            Rate-matrix builder, see `kmatsolver`.
        k_in : list of float
            Initial guess for the rate constants (inverse time).
        center_in : list of float
            Initial guess for the IRF time zero (one element).
        sigma_in : list of float
            Initial guess for the IRF standard deviation (one element).
        X0_in : list or ndarray
            Initial population of each species; held fixed.
        y : ndarray, optional
            Energy axis for the EAS panel. If an ndarray, the spectra are
            plotted against it; if empty or None, against index; any other
            non-empty value leaves the panel blank.
        bounds_dict : dict, optional
            Lower and upper bounds as described above; None uses the defaults.

        Returns
        -------
        res_lsq : scipy.optimize.OptimizeResult
            The least-squares result with two added attributes: `se`, the
            standard error of each parameter from ``inv(J.T @ J) * rmse**2``
            with rmse = ||residual|| / sqrt(n_residuals - n_parameters), and
            `ci`, a (2, n_parameters) array of 95% Student-t confidence bounds
            ``[x - delta, x + delta]``.
        C_fit : ndarray, shape (len(x), n_species)
            Fitted population of each species versus time.
        E_fit : ndarray, shape (n_energy, n_species)
            Fitted evolution-associated spectra, one column per species.
        """
        
        theta_dict = self.parse_theta(k = k_in, center = center_in, sigma = sigma_in)
        theta_in = self.construct_theta(theta_dict)
        
        if bounds_dict == None:
            ## set default parameter bounds
            bounds_dict = {'lb': {}, 'ub':{}}
        
            for count, key in enumerate(list(theta_dict.keys())):
                bounds_dict['lb'][key] = []
                bounds_dict['ub'][key] = []
                if key == 'k':
                    default_bound = [0, np.inf]
                elif key == 'center':
                    default_bound = [-np.inf, np.inf]
                elif key == 'sigma':
                    default_bound = [0, np.inf]
                elif key == 'amplitudes':
                    default_bound = [-np.inf, np.inf]
                for i in range(len(theta_dict[key])):
                    bounds_dict['lb'][key].append(default_bound[0])
                    bounds_dict['ub'][key].append(default_bound[1])
            
        lower = []
        upper = []
        for count, key in enumerate(list(bounds_dict['lb'].keys())):
            lower += bounds_dict['lb'][key]
            upper += bounds_dict['ub'][key]
            
        constraints = (lower, upper)
        
        res_lsq = scipy.optimize.least_squares(self.targetobjective, theta_in, args = (x, kmatrix, X0_in, theta_dict, data), method = 'trf', bounds = constraints)

        theta_out = self.read_theta(res_lsq.x, theta_dict)
        if 'k' in theta_out.keys():
            theta_out['k'][::-1].sort()

        C_fit, E_fit, A_fit = self.varproj(kmatrix, x, theta_out['k'], X0_in, theta_out['center'], theta_out['sigma'], data)

        print('Fit Parameters:')
        print(theta_out)
        print('')
        print('Cost:')
        print(res_lsq.cost)

        fig, ax = plt.subplots(ncols = 2, nrows = 1)

        ax[0].plot(x, C_fit)
        ax[0].set_title('Concentration')
        ax[0].set_xlabel('Time')
        ax[0].set_ylabel('Amplitude')
        ax[0].set_xlim((min(x), max(x)))

        if isinstance(y, np.ndarray):
            ax[1].plot(y, E_fit)
            ax[1].set_xlabel('')
            ax[1].set_xlim((min(y), max(y)))
        elif not y:
            ax[1].plot(E_fit)
        ax[1].set_title('EAS')
    #     ax[1].set_ylabel('Amplitude')

        fig.suptitle('Target Analysis Results', fontsize = 16)

        for plot in ax:
            for axis in ['top', 'bottom', 'left', 'right']:
                plot.spines[axis].set_linewidth(width)
        
        # calculate standard errors (se) and 95% confidence intervals (ci) from jacobian
        J = res_lsq.jac
        res = res_lsq.fun
        n = res.shape[0]
        p = J.shape[1]
        v = n - p
        rmse = np.linalg.norm(res, ord = 2)/np.sqrt(v)
        cov = np.linalg.inv(J.T@J)*rmse**2
        se = np.sqrt(np.diag(cov))
        setattr(res_lsq, 'se', se)
        
        a = 0.05
        delta = se*scipy.stats.t.ppf(1 - a/2, v)
        ci = np.array([res_lsq.x-delta, res_lsq.x+delta])
        setattr(res_lsq, 'ci', ci)             
                
        return res_lsq, C_fit, E_fit
