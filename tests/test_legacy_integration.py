"""
End-to-end runs of the legacy controllers on synthetic smalldata.

These cover the branches merged into integration/merge-all-branches: the
ccm -> energy rename (xcs101632226), the XES error propagation, scanvar filters
and run cache (Dent_xcs101940627), the XAS plotting fixes (kb, xcsx1004021) and
the virtual-dataset reader (feature/efficiency-updates). The YAML pipeline has
its own tests; nothing here touches it.
"""

import inspect

import h5py
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import XSpect.XSpect_Controller as C  # noqa: E402
import XSpect.XSpect_Visualization as V  # noqa: E402
from XSpect.XSpect_Analysis import XESAnalysis  # noqa: E402
from XSpect.model import run as model_run  # noqa: E402

from tests import legacy_synthetic as S  # noqa: E402

CORES = 2
TIMEOUT = 300


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """
    Module-scoped temporary directory with synthetic smalldata for runs 1 and 2.

    Each run is 1200 shots written by legacy_synthetic.write_run. Every test that
    takes the `experiment` fixture reads these same two files; the virtual-dataset
    tests and the pure unit tests do not use them.
    """
    d = tmp_path_factory.mktemp("smalldata")
    for run in (1, 2):
        S.write_run(d, run)
    return d


@pytest.fixture(scope="module")
def experiment(data_dir):
    """Module-scoped spectroscopy_experiment pointed at data_dir instead of S3DF."""
    return S.make_experiment(data_dir)


def no_batch_errors(controller):
    """
    Status lines of `controller` that record a failed or timed-out shot batch.

    primary_analysis_parallel_range never raises for a batch; it logs
    'Error in processing ...' or '... timed out' and drops the batch, so an empty
    list means every submitted batch came back.
    """
    # primary_analysis_parallel_range turns batch exceptions into status lines
    return [s for s in controller.status if s.startswith("Error in processing") or "timed out" in s]


def xes_controller(cache_dir):
    """
    Time-resolved XES controller (XESBatchAnalysisRotation) for runs 1 and 2.

    Uses the synthetic key aliases, loads epix_2/ROI_area as 'epix' with two column
    ROIs ([0, 10] and [15, 25]) kept separate, ten 1 ps time bins from -1 to 8 ps,
    an ADU cutoff of 0.5, a 1 degree rotation of ROI 2, a LiNbO3/Ge crystal
    geometry per ROI, ipm > 1e3 filters on the xray and simultaneous masks, and
    writes run caches under `cache_dir`.
    """
    xes = C.XESBatchAnalysisRotation()
    xes.set_key_aliases(S.KEYS, S.NAMES)
    xes.key_epix = ["epix_2/ROI_area"]
    xes.friendly_name_epix = ["epix"]
    xes.time_bins = np.arange(-1.0, 9.0, 1.0)
    xes.rois = [[0, 10], [15, 25]]
    xes.combine_rois = False
    xes.adu_cutoff = 0.5
    xes.angle = [0, 1]
    xes.crystal_dict = [
        dict(crystal="LiNbO3", h=2, k=3, l=4, radius=250, detector_distance=44.35),
        dict(crystal="Ge", h=6, k=2, l=0, radius=250, detector_distance=44.85),
    ]
    xes.add_filter("xray", "ipm", 1.0e3)
    xes.add_filter("simultaneous", "ipm", 1.0e3)
    xes.cache_dir = str(cache_dir)
    xes.runs = [1, 2]
    return xes


def scanvar_controller(cache_dir, ipm_threshold):
    """
    Scanvar XES controller (ScanAnalysis_1D_XES) for runs 1 and 2.

    Same aliases, epix key, ROIs and ADU cutoff as xes_controller but no time axis
    or crystal geometry; both ipm filters use `ipm_threshold` as their minimum, and
    run caches go under `cache_dir`.
    """
    sc = C.ScanAnalysis_1D_XES()
    sc.set_key_aliases(S.KEYS, S.NAMES)
    sc.key_epix = ["epix_2/ROI_area"]
    sc.friendly_name_epix = ["epix"]
    sc.rois = [[0, 10], [15, 25]]
    sc.combine_rois = False
    sc.adu_cutoff = 0.5
    sc.add_filter("xray", "ipm", ipm_threshold)
    sc.add_filter("simultaneous", "ipm", ipm_threshold)
    sc.cache_dir = str(cache_dir)
    sc.runs = [1, 2]
    return sc


def xas_controller(cls):
    """
    Instance of XAS controller class `cls` set up for the synthetic data.

    Aliases XAS_KEYS/XAS_NAMES (the XES aliases plus epix_2/ROI_0_sum as 'epix'),
    ipm rather than scattering as the normalization channel, ipm > 1e3 filters on
    the xray and simultaneous masks, and runs 1 and 2. No time or energy axis is
    set here: the tests set one, or rely on the class default time axis or on the
    run's mono setpoints.
    """
    xas = cls()
    xas.set_key_aliases(S.XAS_KEYS, S.XAS_NAMES)
    xas.scattering = False
    xas.add_filter("xray", "ipm", 1.0e3)
    xas.add_filter("simultaneous", "ipm", 1.0e3)
    xas.runs = [1, 2]
    return xas


def test_every_controller_constructs():
    """
    Every BatchAnalysis subclass defined in XSpect_Controller (at least ten are
    expected) can be instantiated with no arguments, so no merged branch left a
    controller with a broken __init__.
    """
    classes = [c for _, c in inspect.getmembers(C, inspect.isclass)
               if c.__module__ == C.__name__ and issubclass(c, C.BatchAnalysis)]
    assert len(classes) >= 10
    for cls in classes:
        cls()


def test_ccm_names_are_gone_from_xas_controllers():
    """
    The xcs101632226 rename is complete: XASBatchAnalysis_1D_energy exists and the
    old XASBatchAnalysis_1D_ccm name is not kept as an alias.
    """
    assert hasattr(C, "XASBatchAnalysis_1D_energy")
    assert not hasattr(C, "XASBatchAnalysis_1D_ccm")


# --- time-resolved XES (XESBatchAnalysisRotation) ---------------------------


@pytest.fixture(scope="module")
def xes_one_pass(experiment, tmp_path_factory):
    """
    Module-scoped XES controller after one parallel pass over runs 1 and 2.

    Runs primary_analysis_parallel_range with 400-shot batches on CORES workers
    (six batches in all), caching to its own directory; the read-only tests below
    share its analyzed_runs and combined epix_ROI_*_summed_* results.
    """
    xes = xes_controller(tmp_path_factory.mktemp("cache_one_pass"))
    xes.primary_analysis_parallel_range(CORES, experiment, increment=400, tasktimeout=TIMEOUT)
    return xes


def test_xes_parallel_range_runs_all_batches(xes_one_pass):
    """
    All six 400-shot batches (2 runs x 1200 shots) come back without an error or
    timeout status line, so the shape and value checks that follow are not run on a
    partial result.
    """
    assert no_batch_errors(xes_one_pass) == []
    assert len(xes_one_pass.analyzed_runs) == 6  # 2 runs x 1200 shots / 400


def test_xes_combined_outputs(xes_one_pass):
    """
    For both ROIs the combined normalized difference and its error are
    (time bins, ROWS) arrays; the difference is finite, the error is nonnegative
    where finite and strictly positive on rows 15-24 where the emission line sits,
    and the per-ROI energy axis has one entry per row, so the error propagation
    keeps the line's shot statistics.
    """
    for roi in ("epix_ROI_1", "epix_ROI_2"):
        diff = getattr(xes_one_pass, roi + "_summed_difference_normalized")
        err = getattr(xes_one_pass, roi + "_summed_difference_normalized_std")
        assert diff.shape == (len(xes_one_pass.time_bins), S.ROWS)
        assert diff.shape == err.shape
        assert np.isfinite(diff).all()
        assert np.all(err[np.isfinite(err)] >= 0)
        # rows far from the emission line see no counts at all; the line itself must carry an error
        assert np.all(err[:, 15:25] > 0)
        energy = getattr(xes_one_pass.analyzed_runs[0], roi + "_energy")
        assert energy.shape[0] == diff.shape[1]


def test_xes_pump_signal_only_after_t0(xes_one_pass):
    """
    The significance |diff|/err of the ROI 1 difference exceeds 10 after t0, where
    the synthetic data adds a line at row 24 for pumped shots, and stays below 6
    before it, so the signal lands at the right delays and the errors are not
    underestimated.
    """
    # synthetic data adds a line at row 24 for laser-on shots at positive delay
    diff = xes_one_pass.epix_ROI_1_summed_difference_normalized
    err = xes_one_pass.epix_ROI_1_summed_difference_normalized_std
    t = xes_one_pass.time_bins
    z = np.abs(diff) / err
    assert np.nanmax(z[t > 0.5]) > 10
    assert np.nanmax(z[t < -0.5]) < 6


def test_xes_errors_do_not_depend_on_batching(experiment, tmp_path_factory):
    """
    The median ratio of the ROI 1 laser-on error and normalized-difference std
    between 300-shot batches and 1200-shot batches (one per run) lies within 15% of
    1, so pooling the batch statistics no longer scales the errors with the batch
    count the way adding batch sigmas in quadrature did.
    """
    # combine_runs used to add batch sigmas in quadrature, so errors scaled with
    # the number of batches; after pool_batch_statistics they should not
    results = {}
    for increment in (1200, 300):
        xes = xes_controller(tmp_path_factory.mktemp("cache_inc%d" % increment))
        xes.cache_results = False
        xes.primary_analysis_parallel_range(CORES, experiment, increment=increment, tasktimeout=TIMEOUT)
        assert no_batch_errors(xes) == []
        results[increment] = xes
    for key in ("epix_ROI_1_summed_laser_on_err", "epix_ROI_1_summed_difference_normalized_std"):
        ratio = getattr(results[300], key) / getattr(results[1200], key)
        assert 0.85 < np.nanmedian(ratio) < 1.15, key


def test_xes_run_cache_round_trip(experiment, tmp_path):
    """
    A second primary_analysis_cached pass reuses both run caches, logs 'Every
    requested run was already cached.' and reproduces the first pass exactly, while
    a controller with a finer time axis gets an unusable cache_entry_status whose
    reason names time_bins.
    """
    first = xes_controller(tmp_path)
    first.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)
    assert no_batch_errors(first) == []

    second = xes_controller(tmp_path)
    second.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)
    assert "Every requested run was already cached." in second.status
    np.testing.assert_array_equal(first.epix_ROI_1_summed_difference_normalized,
                                  second.epix_ROI_1_summed_difference_normalized)

    drifted = xes_controller(tmp_path)
    drifted.time_bins = np.arange(-1.0, 9.0, 0.5)
    drifted.increment = 400
    drifted.cache_method = "primary_analysis"
    usable, _, reason = XESAnalysis().cache_entry_status(drifted, 1, cache_dir=str(tmp_path),
                                                        experiment=experiment)
    assert not usable
    assert "time_bins" in reason


# --- scanvar XES (ScanAnalysis_1D_XES) --------------------------------------


def test_scanvar_filters_are_applied(experiment, tmp_path):
    """
    The scanvar controller bins onto the run's scan setpoints (one ipm value per
    setpoint, scanvar_bins equal to SCAN_SETPOINTS) and raising the ipm cut from 1e3
    to 1.2e4 keeps 20-40% of the binned shots, as expected for ipm uniform on
    [5e3, 1.5e4], so the filters act on what is binned.
    """
    counts = {}
    for threshold in (1.0e3, 1.2e4):
        sc = scanvar_controller(tmp_path / ("t%d" % threshold), threshold)
        sc.primary_analysis_parallel_range(CORES, experiment, increment=400, tasktimeout=TIMEOUT)
        assert no_batch_errors(sc) == []
        counts[threshold] = sum(r.epix_ROI_1_simultaneous_laser_scanvar_reduced_bincount.sum()
                                for r in sc.analyzed_runs)
        r = sc.analyzed_runs[0]
        assert r.ipm_simultaneous_laser_scanvar_binned.shape == (len(S.SCAN_SETPOINTS),)
        assert r.scanvar_bins.tolist() == S.SCAN_SETPOINTS.tolist()
    # ipm is uniform on [5e3, 1.5e4]; a 1.2e4 cut keeps about 30% of shots
    assert 0.2 < counts[1.2e4] / counts[1.0e3] < 0.4


def test_reduce_det_scanvar_takes_1d_keys():
    """
    reduce_det_scanvar bins a 1D key (ipm) into per-bin sums and counts, and a shot
    with index -1 (outside the setpoints) is skipped rather than wrapped into the
    last bin, which np.add.at used to do silently.
    """
    run = type("Run", (), {"update_status": lambda self, msg: None})()
    run.ipm = np.arange(6, dtype=float)
    run.idx = np.array([0, 0, 1, 1, 2, -1])
    run.bins = np.array([1.0, 2.0, 3.0])
    XESAnalysis().reduce_det_scanvar(run, "ipm", "idx", "bins")
    np.testing.assert_array_equal(run.ipm_scanvar_reduced, [1.0, 5.0, 4.0])
    np.testing.assert_array_equal(run.ipm_scanvar_reduced_bincount, [2, 2, 1])
    # index -1 (outside the setpoints) is skipped, not wrapped into the last bin
    assert np.isnan(run.ipm_scanvar_reduced_std[2])


# --- XAS after the ccm -> energy rename -------------------------------------


def test_xas_1d_energy_recovers_edge(experiment):
    """
    The 1D energy controller (XASBatchAnalysis_1D_energy) bins onto the unique mono
    setpoints and its laser-off epix/ipm ratio reproduces the synthetic edge (0.2 +
    sigmoid at 7.12 keV, 2 eV scale) to 0.2%, so the XAS path still works end to
    end after the ccm -> energy rename.
    """
    xas = xas_controller(C.XASBatchAnalysis_1D_energy)
    xas.primary_analysis_loop(experiment)
    r = xas.analyzed_runs[0]
    mu = r.epix_xray_not_laser_energy_binned / r.ipm_xray_not_laser_energy_binned
    expected = 0.2 + 1.0 / (1.0 + np.exp(-(S.ENERGY_SETPOINTS - 7.12) / 0.002))
    np.testing.assert_allclose(mu, expected, rtol=2e-3)


def test_xas_1d_time_runs(experiment):
    """
    XASBatchAnalysis_1D_time runs on the synthetic data and bins the laser-on epix
    signal onto its default 240-point time axis, one value per time bin.
    """
    xas = xas_controller(C.XASBatchAnalysis_1D_time)
    xas.primary_analysis_loop(experiment)
    r = xas.analyzed_runs[0]
    assert r.epix_simultaneous_laser_time_binned.shape == xas.time_bins.shape


@pytest.fixture(scope="module")
def xas_2d(experiment):
    """
    Module-scoped 2D (time x energy) XAS analysis plus its XASVisualization.

    XASBatchAnalysis with five 2 ps time bins from -1 to 7 ps over runs 1 and 2,
    followed by XASVisualization.combine_spectra, which sums the laser-on/off epix
    and ipm planes over runs into summed_laser_on/off and summed_norm_on/off on the
    controller. Returns (controller, visualization).
    """
    xas = xas_controller(C.XASBatchAnalysis)
    xas.time_bins = np.arange(-1.0, 9.0, 2.0)
    xas.primary_analysis_loop(experiment)
    v = V.XASVisualization()
    v.combine_spectra(xas, "epix_simultaneous_laser_time_energy_binned",
                      "epix_xray_not_laser_time_energy_binned",
                      "ipm_simultaneous_laser_time_energy_binned",
                      "ipm_xray_not_laser_time_energy_binned")
    return xas, v


def test_xas_2d_difference_plot(xas_2d):
    """
    plot_2d_difference_spectrum stores difference_spectrum, shaped (time bins,
    energy bins), together with laser_on_spectrum and the time-pooled 1D
    laser_off_spectrum on the controller, with difference = on - off, so the arrays
    behind the contour plot can be checked numerically.
    """
    xas, v = xas_2d
    v.plot_2d_difference_spectrum(xas)
    assert xas.difference_spectrum.shape == (len(xas.time_bins), len(xas.energy_bins))
    np.testing.assert_allclose(xas.difference_spectrum,
                               xas.laser_on_spectrum - xas.laser_off_spectrum)


def test_xas_2d_alldarks_matches_pooled_dark(xas_2d):
    """
    alldarks=True yields the same difference spectrum as the default because the
    laser-off reference is already pooled over time bins; the kb implementation
    subtracted a single number instead.
    """
    # the kb implementation subtracted a single number; the dark is already pooled
    # over time bins, so alldarks must give the same spectrum
    xas, v = xas_2d
    v.plot_2d_difference_spectrum(xas)
    pooled = np.array(xas.difference_spectrum)
    v.plot_2d_difference_spectrum(xas, alldarks=True)
    np.testing.assert_allclose(xas.difference_spectrum, pooled)


def test_xas_plots_accept_pre_rename_objects(xas_2d):
    """
    plot_2d_difference_spectrum accepts an object carrying the pre-rename ccm_bins
    attribute instead of energy_bins, so analyses pickled before xcs101632226 can
    still be plotted.
    """
    xas, v = xas_2d
    old = type("OldAnalysis", (), {})()
    for name in ("summed_laser_on", "summed_laser_off", "summed_norm_on", "summed_norm_off", "time_bins"):
        setattr(old, name, getattr(xas, name))
    old.ccm_bins = xas.energy_bins
    v.plot_2d_difference_spectrum(old)
    assert old.difference_spectrum.shape == xas.difference_spectrum.shape


# --- virtual-dataset reader (feature/efficiency-updates) --------------------


def write_joined_run(directory, run=7, parts=3, shots_per_part=50):
    """
    Write an LCLS-II style joined smalldata run assembled from part files.

    Writes `parts` files named <EXPERIMENT_ID>_Run%04d_part%d.h5 in `directory`,
    each holding `shots_per_part` shots of lightStatus/xray (all 1),
    lightStatus/laser (alternating 0/1), ipm4/sum (normal, mean 1e4) and a
    (shots, 4) epix_2/ROI_0_sum, then the run file (legacy_synthetic.run_path)
    whose datasets are h5py virtual datasets stacking the parts along axis 0 by
    relative file name. Returns the full arrays keyed by dataset name.
    """
    rng = np.random.default_rng(0)
    data = {"lightStatus/xray": np.ones(parts * shots_per_part, dtype=np.int64),
            "lightStatus/laser": (np.arange(parts * shots_per_part) % 2).astype(np.int64),
            "ipm4/sum": rng.normal(1e4, 1e3, parts * shots_per_part),
            "epix_2/ROI_0_sum": rng.normal(0, 1, (parts * shots_per_part, 4))}
    part_names = []
    for p in range(parts):
        name = "%s_Run%04d_part%d.h5" % (S.EXPERIMENT_ID, run, p)
        part_names.append(name)
        sl = slice(p * shots_per_part, (p + 1) * shots_per_part)
        with h5py.File(directory / name, "w") as fh:
            for key, arr in data.items():
                fh[key] = arr[sl]
    with h5py.File(S.run_path(directory, run), "w") as fh:
        for key, arr in data.items():
            layout = h5py.VirtualLayout(shape=arr.shape, dtype=arr.dtype)
            for p, name in enumerate(part_names):
                shape = (shots_per_part,) + arr.shape[1:]
                layout[p * shots_per_part:(p + 1) * shots_per_part] = h5py.VirtualSource(name, key, shape=shape)
            fh.create_virtual_dataset(key, layout)
    return data


def test_virtual_read_plan_and_fallback(tmp_path):
    """
    _plan_virtual_read maps a joined run onto its part files with inclusive row
    bounds, _read_sources reassembles a 2D key part by part, read_virtual_parallel
    matches the data where fork is available (and returns {} where it is not), and
    the model spectroscopy_run reads the right 150 shots through either path, so
    the parallel read returns the same data as the serial one.
    """
    data = write_joined_run(tmp_path)
    path = S.run_path(tmp_path, 7)
    with h5py.File(path, "r") as fh:
        blocks = model_run._plan_virtual_read(fh, "ipm4/sum")
        assert [(lo, hi) for _, _, lo, hi in sorted(blocks, key=lambda b: b[2])] == [(0, 49), (50, 99), (100, 149)]
        blocks = model_run._plan_virtual_read(fh, "epix_2/ROI_0_sum")
    # each part file read on its own (what a worker does) reassembles the 2D dataset
    out = np.empty_like(data["epix_2/ROI_0_sum"])
    for part, dset, lo, hi in blocks:
        ((_, lo, hi, arr),) = model_run._read_sources((part, [("k", dset, lo, hi)]))
        out[lo:hi + 1] = arr
    np.testing.assert_array_equal(out, data["epix_2/ROI_0_sum"])

    # with fork (Linux) the parallel read must return every key; without it (Windows) it returns {}
    import multiprocessing
    fast = model_run.read_virtual_parallel(path, list(data))
    if "fork" in multiprocessing.get_all_start_methods():
        assert set(fast) == set(data), "parallel read silently fell back to {}"
    else:
        assert fast == {}
    for key, arr in fast.items():
        np.testing.assert_array_equal(arr, data[key])

    run = model_run.spectroscopy_run(S.make_experiment(tmp_path), 7)
    run.get_run_shot_properties()
    run.load_run_keys(["ipm4/sum", "epix_2/ROI_0_sum"], ["ipm", "epix"])
    assert run.total_shots == 150
    np.testing.assert_array_equal(run.ipm, data["ipm4/sum"])
    np.testing.assert_array_equal(run.epix, data["epix_2/ROI_0_sum"])


def test_virtual_read_skips_plain_datasets(tmp_path):
    """
    _plan_virtual_read returns None for a plain (non-virtual) dataset, so ordinary
    single-file smalldata runs keep taking the serial read path.
    """
    S.write_run(tmp_path, 3, n=20)
    with h5py.File(S.run_path(tmp_path, 3), "r") as fh:
        assert model_run._plan_virtual_read(fh, "ipm4/sum") is None


# --- fixes made while integrating the merged branches ------------------------


def rixs_controller(cls, cache_dir):
    """
    RIXS controller of class `cls` for runs 1 and 2 on the synthetic data.

    Same aliases, epix key, column ROIs, ADU cutoff, ROI 2 rotation, crystal
    geometry and ipm filters as xes_controller, with run caches under `cache_dir`.
    No time or energy axis is set, so the run's mono setpoints supply the
    incident-energy axis unless a test sets one.
    """
    rixs = cls()
    rixs.set_key_aliases(S.KEYS, S.NAMES)
    rixs.key_epix = ["epix_2/ROI_area"]
    rixs.friendly_name_epix = ["epix"]
    rixs.rois = [[0, 10], [15, 25]]
    rixs.combine_rois = False
    rixs.adu_cutoff = 0.5
    rixs.angle = [0, 1]
    rixs.crystal_dict = [
        dict(crystal="LiNbO3", h=2, k=3, l=4, radius=250, detector_distance=44.35),
        dict(crystal="Ge", h=6, k=2, l=0, radius=250, detector_distance=44.85),
    ]
    rixs.add_filter("xray", "ipm", 1.0e3)
    rixs.add_filter("simultaneous", "ipm", 1.0e3)
    rixs.cache_dir = str(cache_dir)
    rixs.runs = [1, 2]
    return rixs


def test_rixs_2d_batches_share_the_run_energy_axis_and_combine(experiment, tmp_path):
    """
    Each 600-shot RIXSBatchAnalysis_2D batch is binned onto the whole run's 11 mono
    setpoints although it sees only part of the energy scan, so all four batches
    share the (time, energy, pixel) shape and combine_rixs_batches can sum them into
    epix_ROI_1_summed_laser_on with a matching laser-off error.
    """
    # a 600-shot batch sees only part of the 11-step energy scan; every batch must
    # still be binned onto the whole run's setpoints so the batches can be summed
    rixs = rixs_controller(C.RIXSBatchAnalysis_2D, tmp_path)
    rixs.time_bins = np.arange(-1.0, 9.0, 2.0)
    rixs.primary_analysis_parallel_range(CORES, experiment, increment=600, tasktimeout=TIMEOUT)
    assert no_batch_errors(rixs) == []
    assert len(rixs.analyzed_runs) == 4
    for batch in rixs.analyzed_runs:
        np.testing.assert_array_equal(batch.energy_bins, S.ENERGY_SETPOINTS)
        assert batch.epix_ROI_1_simultaneous_laser_reduced_time_energy_binned.shape == (5, 11, S.ROWS)
        assert batch.epix_ROI_2_xray_not_laser_reduced_time_energy_binned.shape == (5, 11, S.ROWS)
    on = rixs.epix_ROI_1_summed_laser_on
    assert on.shape == (5, 11, S.ROWS)
    np.testing.assert_allclose(on, sum(b.epix_ROI_1_simultaneous_laser_reduced_time_energy_binned
                                       for b in rixs.analyzed_runs))
    assert rixs.epix_ROI_1_summed_laser_off_err.shape == on.shape
    assert rixs.analyzed_runs[0].epix_ROI_1_energy.shape == (S.ROWS,)


def test_rixs_1d_runs_without_a_time_axis(experiment):
    """
    RIXSBatchAnalysis_1D processes a whole run with no time axis set, producing
    (energy bins, pixels) planes and no time_bins attribute, and the laser-on
    bincount sums to more than 40% of the run's 1200 shots, so the shots are
    really being binned.
    """
    rixs = rixs_controller(C.RIXSBatchAnalysis_1D, "unused")
    f = rixs.primary_analysis(experiment, 1)
    assert f.epix_ROI_1_simultaneous_laser_reduced_energy_binned.shape == (len(S.ENERGY_SETPOINTS), S.ROWS)
    assert f.epix_ROI_2_xray_not_laser_reduced_energy_binned.shape == (len(S.ENERGY_SETPOINTS), S.ROWS)
    assert not hasattr(f, "time_bins")
    # every laser-on shot that passed the ipm filter lands in some energy bin
    assert f.epix_ROI_1_simultaneous_laser_reduced_bincount.sum() > 0.4 * 1200


def test_rixs_scattering_normalization_no_longer_crashes_on_a_name_error(experiment):
    """
    With scattering=True on a file that lacks epix10k2M/azav_azav, the batch error
    returned by primary_analysis_range is h5py's missing-key message ('component
    not found') rather than the NameError the scattering branch used to raise.
    """
    rixs = rixs_controller(C.RIXSBatchAnalysis_2D, "unused")
    rixs.time_bins = np.arange(-1.0, 9.0, 2.0)
    rixs.scattering = True
    out = rixs.primary_analysis_range(experiment, 1, (0, 599))
    # the synthetic file has no scattering key, so the failure must now be the missing key
    assert isinstance(out, dict) and "component not found" in out["error"]


def test_static_xas_matches_the_1d_energy_controller(experiment):
    """
    XASBatchAnalysis.primary_analysis_static produces exactly the energy-binned
    epix and ipm sums and the laser-off bincount that XASBatchAnalysis_1D_energy
    produces for run 1, so the static method is a faithful stand-in for the 1D
    energy controller.
    """
    static = xas_controller(C.XASBatchAnalysis).primary_analysis_static(experiment, 1)
    energy = xas_controller(C.XASBatchAnalysis_1D_energy)
    energy.primary_analysis_loop(experiment)
    for key in ("epix_simultaneous_laser_energy_binned", "epix_xray_not_laser_energy_binned",
                "ipm_simultaneous_laser_energy_binned", "ipm_xray_not_laser_energy_binned",
                "epix_xray_not_laser_bincount"):
        np.testing.assert_array_equal(getattr(static, key), getattr(energy.analyzed_runs[0], key))


def test_missing_time_axis_raises_a_clear_error(experiment):
    """
    XASBatchAnalysis.primary_analysis_loop with no time_bins and no mintime/maxtime
    plus numpoints or time_step raises a ValueError that names time_bins instead of
    failing deep inside the binning.
    """
    xas = xas_controller(C.XASBatchAnalysis)
    with pytest.raises(ValueError, match="time_bins"):
        xas.primary_analysis_loop(experiment)


def test_shot_batches_cover_every_shot(experiment, tmp_path):
    """
    500-shot batches of a 1200-shot run cover [0, 500), [500, 1000) and
    [1000, 1200), and their summed time-binned spectra and bincounts equal the
    whole-run result, so the inclusive (first, last) shot ranges no longer drop each
    batch's final shot.
    """
    # ranges are inclusive (first, last); the batch slice used to stop one short
    xes = xes_controller(tmp_path)
    xes.cache_results = False
    xes.runs = [1]
    xes.primary_analysis_parallel_range(CORES, experiment, increment=500, tasktimeout=TIMEOUT)
    assert [(b.start_index, b.end_index) for b in xes.analyzed_runs] == [(0, 500), (500, 1000), (1000, 1200)]
    whole = xes_controller(tmp_path)
    f = whole.primary_analysis(experiment, 1)
    np.testing.assert_allclose(sum(b.epix_ROI_1_simultaneous_laser_reduced_time_binned for b in xes.analyzed_runs),
                               f.epix_ROI_1_simultaneous_laser_reduced_time_binned)
    np.testing.assert_array_equal(sum(b.epix_ROI_1_simultaneous_laser_reduced_bincount for b in xes.analyzed_runs),
                                  f.epix_ROI_1_simultaneous_laser_reduced_bincount)


def test_filter_nan_drops_nan_shots():
    """
    filter_nan clears the shot mask wherever the filter key (ipm) is NaN and leaves
    the other shots untouched.
    """
    run = type("Run", (), {"update_status": lambda self, msg: None})()
    run.xray = np.ones(5, dtype=int)
    run.ipm = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    XESAnalysis().filter_nan(run, "xray", "ipm")
    np.testing.assert_array_equal(run.xray, [1, 0, 1, 0, 1])


# --- second wave: axes on the parent, cache config, pooled statistics ----------


def test_parallel_range_builds_the_time_axis_on_the_parent(experiment, tmp_path):
    """
    When only mintime/maxtime/time_step are given, primary_analysis_parallel_range
    builds time_bins on the parent controller rather than only inside the Pool
    workers, so cache_config records the axis (and end_index) and
    post_analysis.noise_floor can run on the combined result.
    """
    # mintime/maxtime/time_step used to be turned into time_bins only inside the Pool
    # workers, leaving the parent with time_bins=None for the cache and post-processing
    from XSpect.XSpect_PostProcessing import post_analysis

    xes = xes_controller(tmp_path)
    xes.time_bins = None
    xes.mintime, xes.maxtime, xes.time_step = -1.0, 8.0, 1.0
    xes.cache_results = False
    xes.runs = [1]
    xes.primary_analysis_parallel_range(CORES, experiment, increment=400, tasktimeout=TIMEOUT)
    assert xes.time_bins is not None and len(xes.time_bins) == 10
    config = XESAnalysis().cache_config(xes)
    assert config["time_bins"] is not None and config["time_step"] == 1.0
    assert "end_index" in config
    # synthetic delays span -1 to 9 ps, so t0=1 leaves two populated pre-t0 bins
    floor = post_analysis().noise_floor(xes, "epix_ROI_1", t0=1.0, method="pre_t0")
    assert np.isfinite(floor["noise"])


def test_cache_notices_a_time_step_change(experiment, tmp_path):
    """
    Changing time_step from 1.0 to 0.5 ps with the same mintime/maxtime makes
    primary_analysis_cached reprocess the runs (a status line mentions reprocessing
    and time) and return 19 time bins instead of 10, so a cache made for one axis
    is not reused for another.
    """
    coarse = xes_controller(tmp_path)
    coarse.time_bins = None
    coarse.mintime, coarse.maxtime, coarse.time_step = -1.0, 8.0, 1.0
    coarse.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)
    assert coarse.epix_ROI_1_summed_difference_normalized.shape[0] == 10

    fine = xes_controller(tmp_path)
    fine.time_bins = None
    fine.mintime, fine.maxtime, fine.time_step = -1.0, 8.0, 0.5
    fine.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)
    assert any("reprocessing" in s and "time" in s for s in fine.status)
    assert fine.epix_ROI_1_summed_difference_normalized.shape[0] == 19


def test_fresh_kernel_can_list_and_merge_caches(experiment, tmp_path):
    """
    A fresh controller with increment=None lists both run caches as usable (with
    or without an experiment), merges them while adopting the cached batch size of
    400 and reproduces the original result, while an explicitly different increment
    is still reported as a config mismatch.
    """
    first = xes_controller(tmp_path)
    first.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)

    # a controller that has not run yet has increment=None; the cache's batch size is adopted
    fresh = xes_controller(tmp_path)
    analysis = XESAnalysis()
    rows = analysis.cache_inventory(fresh, experiment, verbose=False)
    assert [row["run"] for row in rows] == [1, 2] and all(row["usable"] for row in rows)
    rows_no_experiment = analysis.cache_inventory(fresh, verbose=False)
    assert all(row["usable"] for row in rows_no_experiment)
    analysis.merge_run_caches(fresh, runs=[1, 2], cache_dir=str(tmp_path), experiment=experiment)
    assert fresh.increment == 400
    np.testing.assert_array_equal(fresh.epix_ROI_1_summed_difference_normalized,
                                  first.epix_ROI_1_summed_difference_normalized)
    # a different batch size, once set, is still a config mismatch
    other = xes_controller(tmp_path)
    other.increment = 300
    other.cache_method = "primary_analysis"
    usable, _, reason = analysis.cache_entry_status(other, 1, cache_dir=str(tmp_path), experiment=experiment)
    assert not usable and "increment" in reason


def test_xas_parallel_loop_runs_and_carries_the_energy_axis(experiment):
    """
    XASBatchAnalysis_1D_energy.primary_analysis_parallel_loop runs (imap used to
    pass the run into the experiment slot and raise TypeError), returns one result
    per run, copies the worker-derived energy_bins onto the parent and matches the
    serial loop exactly.
    """
    # imap passed the run into the experiment slot, so this always raised TypeError
    serial = xas_controller(C.XASBatchAnalysis_1D_energy)
    serial.primary_analysis_loop(experiment)
    parallel = xas_controller(C.XASBatchAnalysis_1D_energy)
    parallel.primary_analysis_parallel_loop(CORES, experiment)
    assert len(parallel.analyzed_runs) == 2
    np.testing.assert_array_equal(parallel.energy_bins, serial.energy_bins)
    for a, b in zip(serial.analyzed_runs, parallel.analyzed_runs):
        np.testing.assert_array_equal(a.epix_xray_not_laser_energy_binned, b.epix_xray_not_laser_energy_binned)


def test_pooled_batch_statistics_are_unbiased():
    """
    pool_batch_statistics pools ddof=0 batch spreads as
    sqrt(sum_m n_m s_m^2 / (N - M)) with err = std * sqrt(N), and the result is not
    biased low against the ddof=1 spread of all shots, which the earlier (n_m - 1)
    weighting was.
    """
    rng = np.random.default_rng(1)
    shots = rng.normal(5.0, 2.0, size=(300, 3))      # 300 shots in one bin, 3 pixels
    batches = []
    for part in (shots[:100], shots[100:]):
        b = type("Batch", (), {})()
        b.summed = part.sum(axis=0)[None, :]
        b.std = part.std(axis=0, ddof=0)[None, :]
        b.count = np.array([part.shape[0]])
        batches.append(b)
    pooled = XESAnalysis().pool_batch_statistics(batches, "summed", "std", "count")
    n1, n2 = 100, 200
    expected = np.sqrt((n1 * batches[0].std**2 + n2 * batches[1].std**2) / (n1 + n2 - 2))
    np.testing.assert_allclose(pooled["std"], expected)
    np.testing.assert_allclose(pooled["err"], expected * np.sqrt(300))
    # within-batch pooling of ddof=0 spreads must not be biased low against the sample spread
    assert np.all(pooled["std"] > 0.98 * shots.std(axis=0, ddof=1))


def test_static_xas_honors_user_energy_bins(experiment):
    """
    primary_analysis_static bins onto a user-supplied energy_bins (every other
    setpoint, six values) instead of the run's setpoints and records that axis on
    the returned run.
    """
    xas = xas_controller(C.XASBatchAnalysis)
    xas.energy_bins = S.ENERGY_SETPOINTS[::2]
    f = xas.primary_analysis_static(experiment, 1)
    assert f.epix_xray_not_laser_energy_binned.shape == (6,)
    np.testing.assert_array_equal(f.energy_bins, S.ENERGY_SETPOINTS[::2])


def test_snr_window_keeps_empty_time_bins_nan():
    """
    snr_window keeps a fully NaN (empty) delay bin NaN in the integrated trace
    instead of letting nansum turn it into zero, while still returning a finite SNR
    from the populated bins.
    """
    from XSpect.XSpect_PostProcessing import post_analysis

    run = type("Run", (), {})()
    run.epix_ROI_1_energy = np.arange(40.0)
    exp = type("Exp", (), {})()
    exp.analyzed_runs = [run]
    exp.time_bins = np.arange(-3.0, 7.0, 1.0)
    diff = np.zeros((10, 40))
    diff[:3] = np.random.default_rng(0).normal(0, 1e-3, (3, 40))   # pre-t0 noise
    diff[5] = np.nan                                               # an empty delay bin
    diff[3:] += 0.01
    diff[5] = np.nan
    exp.epix_ROI_1_summed_difference_normalized = diff
    out = post_analysis().snr_window(exp, "epix_ROI_1", [10, 20], t0=0.0)
    assert np.isnan(out["trace"][5]) and np.isfinite(out["snr"])


# --- review follow-ups: cache validation, static dispatch, shared energy grids ----


def test_cache_sees_a_user_filter_change(experiment, tmp_path):
    """
    Changing a user filter threshold (ipm 1e3 to 1.2e4) makes primary_analysis_cached
    reprocess instead of reusing the cache, because the user's filters are part of the
    cache config while the analysis's own delay filters are not.
    """
    loose = xes_controller(tmp_path)
    loose.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)
    config = XESAnalysis().cache_config(loose)
    assert [f["FilterKey"] for f in config["user_filters"]] == ["ipm", "ipm"]
    assert all("delays" != f["FilterKey"] for f in config["user_filters"])

    tight = xes_controller(tmp_path)
    tight.filters = []
    tight.add_filter("xray", "ipm", 1.2e4)
    tight.add_filter("simultaneous", "ipm", 1.2e4)
    tight.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)
    assert any("reprocessing" in s and "user_filters" in s for s in tight.status)
    assert tight.epix_ROI_1_summed_laser_on_bincount.sum() < 0.5 * loose.epix_ROI_1_summed_laser_on_bincount.sum()


def test_static_dispatch_does_not_need_a_time_axis(experiment, tmp_path):
    """
    A controller with no time configuration can still dispatch a static per-batch
    method: _prepare_runs skips the time axis when cache_method names a static method
    and insists on it otherwise.
    """
    xes = xes_controller(tmp_path)
    xes.time_bins = None
    xes.cache_method = "primary_analysis_static"
    xes._prepare_runs(experiment)
    assert xes.time_bins is None
    xes.cache_method = "primary_analysis"
    with pytest.raises(ValueError, match="time axis"):
        xes._prepare_runs(experiment)

    static = xes_controller(tmp_path)
    static.time_bins = None
    static.cache_results = False
    static.runs = [1]
    static.primary_analysis_parallel_range(CORES, experiment, increment=600, tasktimeout=TIMEOUT,
                                           method=static.primary_analysis_static, combine=False)
    assert not any("time axis" in s for s in static.status)


def _broken_batch_method(**kwargs):
    """A per-batch method that always fails; module level so the Pool can pickle it."""
    raise RuntimeError("worker failure")


def test_force_reprocess_that_loses_every_batch_raises(experiment, tmp_path):
    """
    When every replacement batch of a forced reprocess fails, primary_analysis_cached
    raises instead of quietly merging the previous cache of that run.
    """
    first = xes_controller(tmp_path)
    first.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT)

    again = xes_controller(tmp_path)
    with pytest.raises(RuntimeError, match="not cached"):
        again.primary_analysis_cached(CORES, experiment, 400, tasktimeout=TIMEOUT, force=True,
                                      method=_broken_batch_method)


def test_reduce_detector_2d_single_shot_bins_have_nan_spread():
    """A time-energy bin holding one shot reports NaN spread, as the 1D reducer does, not 0."""
    run = type("Run", (), {"update_status": lambda self, msg: None})()
    run.sig = np.array([1.0, 2.0, 4.0, 7.0])
    run.time_bins = np.array([0.0, 1.0])
    run.energy_bins = np.array([0.0, 1.0])
    run.ti = np.array([0, 0, 1, 1])
    run.ei = np.array([0, 0, 0, 1])
    XESAnalysis().reduce_detector_2D(run, "sig", "time_bins", "ti", "energy_bins", "ei", average=False)
    np.testing.assert_array_equal(run.sig_bincount, [[2, 0], [1, 1]])
    assert np.isclose(run.sig_std[0, 0], 0.5)
    assert np.isnan(run.sig_std[1, 0]) and np.isnan(run.sig_std[1, 1]) and np.isnan(run.sig_std[0, 1])


def test_cumulative_counts_pooled_reference_once(xes_one_pass):
    """
    With average_laser_off=True the pooled laser-off count is tiled into every time
    bin; snr_vs_scans must count those shots once, not once per bin.
    """
    steps = XESAnalysis().combine_runs_cumulative(xes_one_pass, group_by="run", average_laser_off=True)
    off_shots = sum(np.nansum(b.epix_ROI_1_xray_not_laser_reduced_bincount) for b in xes_one_pass.analyzed_runs)
    assert steps[-1]["shots_laser_off"] == pytest.approx(off_shots)
    plain = XESAnalysis().combine_runs_cumulative(xes_one_pass, group_by="run", average_laser_off=False)
    assert plain[-1]["shots_laser_off"] == pytest.approx(off_shots)


def test_combine_spectra_refuses_runs_on_different_energy_axes():
    """Without interpolation, runs binned onto different energy axes cannot be summed."""
    def fake_run(bins):
        r = type("Run", (), {})()
        r.energy_bins = bins
        for key in ("on", "off", "non", "noff"):
            setattr(r, key, np.ones((3, bins.size)))
        return r
    xas = type("XAS", (), {})()
    xas.analyzed_runs = [fake_run(np.linspace(7.1, 7.2, 5)), fake_run(np.linspace(7.11, 7.21, 5))]
    with pytest.raises(ValueError, match="one energy axis"):
        V.XASVisualization().combine_spectra(xas, "on", "off", "non", "noff", interpolate=True)
    xas.analyzed_runs = [fake_run(np.linspace(7.1, 7.2, 5)), fake_run(np.linspace(7.1, 7.2, 5))]
    V.XASVisualization().combine_spectra(xas, "on", "off", "non", "noff", interpolate=True)
    assert xas.summed_laser_on.shape == (3, 5)


def test_xas_parallel_loop_shares_one_energy_grid(tmp_path_factory):
    """
    Runs with different mono setpoints are binned onto the first run's grid in the
    parallel loop, as in the serial loop, instead of each worker deriving its own.
    """
    d = tmp_path_factory.mktemp("grids")
    S.write_run(d, 1)
    saved = S.ENERGY_SETPOINTS
    S.ENERGY_SETPOINTS = saved[:7]
    try:
        S.write_run(d, 3, n=800)
    finally:
        S.ENERGY_SETPOINTS = saved
    exp = S.make_experiment(d)
    serial = xas_controller(C.XASBatchAnalysis_1D_energy)
    serial.runs = [1, 3]
    serial.primary_analysis_loop(exp)
    parallel = xas_controller(C.XASBatchAnalysis_1D_energy)
    parallel.runs = [1, 3]
    parallel.primary_analysis_parallel_loop(CORES, exp)
    for s_run, p_run in zip(serial.analyzed_runs, parallel.analyzed_runs):
        np.testing.assert_array_equal(s_run.energy_bins, saved)
        np.testing.assert_array_equal(p_run.energy_bins, saved)
        np.testing.assert_array_equal(s_run.epix_xray_not_laser_energy_binned, p_run.epix_xray_not_laser_energy_binned)
