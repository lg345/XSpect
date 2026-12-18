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
    d = tmp_path_factory.mktemp("smalldata")
    for run in (1, 2):
        S.write_run(d, run)
    return d


@pytest.fixture(scope="module")
def experiment(data_dir):
    return S.make_experiment(data_dir)


def no_batch_errors(controller):
    # primary_analysis_parallel_range turns batch exceptions into status lines
    return [s for s in controller.status if s.startswith("Error in processing") or "timed out" in s]


def xes_controller(cache_dir):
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
    xas = cls()
    xas.set_key_aliases(S.XAS_KEYS, S.XAS_NAMES)
    xas.scattering = False
    xas.add_filter("xray", "ipm", 1.0e3)
    xas.add_filter("simultaneous", "ipm", 1.0e3)
    xas.runs = [1, 2]
    return xas


def test_every_controller_constructs():
    classes = [c for _, c in inspect.getmembers(C, inspect.isclass)
               if c.__module__ == C.__name__ and issubclass(c, C.BatchAnalysis)]
    assert len(classes) >= 10
    for cls in classes:
        cls()


def test_ccm_names_are_gone_from_xas_controllers():
    assert hasattr(C, "XASBatchAnalysis_1D_energy")
    assert not hasattr(C, "XASBatchAnalysis_1D_ccm")


# --- time-resolved XES (XESBatchAnalysisRotation) ---------------------------


@pytest.fixture(scope="module")
def xes_one_pass(experiment, tmp_path_factory):
    xes = xes_controller(tmp_path_factory.mktemp("cache_one_pass"))
    xes.primary_analysis_parallel_range(CORES, experiment, increment=400, tasktimeout=TIMEOUT)
    return xes


def test_xes_parallel_range_runs_all_batches(xes_one_pass):
    assert no_batch_errors(xes_one_pass) == []
    assert len(xes_one_pass.analyzed_runs) == 6  # 2 runs x 1200 shots / 400


def test_xes_combined_outputs(xes_one_pass):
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
    # synthetic data adds a line at row 24 for laser-on shots at positive delay
    diff = xes_one_pass.epix_ROI_1_summed_difference_normalized
    err = xes_one_pass.epix_ROI_1_summed_difference_normalized_std
    t = xes_one_pass.time_bins
    z = np.abs(diff) / err
    assert np.nanmax(z[t > 0.5]) > 10
    assert np.nanmax(z[t < -0.5]) < 6


def test_xes_errors_do_not_depend_on_batching(experiment, tmp_path_factory):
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
    xas = xas_controller(C.XASBatchAnalysis_1D_energy)
    xas.primary_analysis_loop(experiment)
    r = xas.analyzed_runs[0]
    mu = r.epix_xray_not_laser_energy_binned / r.ipm_xray_not_laser_energy_binned
    expected = 0.2 + 1.0 / (1.0 + np.exp(-(S.ENERGY_SETPOINTS - 7.12) / 0.002))
    np.testing.assert_allclose(mu, expected, rtol=2e-3)


def test_xas_1d_time_runs(experiment):
    xas = xas_controller(C.XASBatchAnalysis_1D_time)
    xas.primary_analysis_loop(experiment)
    r = xas.analyzed_runs[0]
    assert r.epix_simultaneous_laser_time_binned.shape == xas.time_bins.shape


@pytest.fixture(scope="module")
def xas_2d(experiment):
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
    xas, v = xas_2d
    v.plot_2d_difference_spectrum(xas)
    assert xas.difference_spectrum.shape == (len(xas.time_bins), len(xas.energy_bins))
    np.testing.assert_allclose(xas.difference_spectrum,
                               xas.laser_on_spectrum - xas.laser_off_spectrum)


def test_xas_2d_alldarks_matches_pooled_dark(xas_2d):
    # the kb implementation subtracted a single number; the dark is already pooled
    # over time bins, so alldarks must give the same spectrum
    xas, v = xas_2d
    v.plot_2d_difference_spectrum(xas)
    pooled = np.array(xas.difference_spectrum)
    v.plot_2d_difference_spectrum(xas, alldarks=True)
    np.testing.assert_allclose(xas.difference_spectrum, pooled)


def test_xas_plots_accept_pre_rename_objects(xas_2d):
    xas, v = xas_2d
    old = type("OldAnalysis", (), {})()
    for name in ("summed_laser_on", "summed_laser_off", "summed_norm_on", "summed_norm_off", "time_bins"):
        setattr(old, name, getattr(xas, name))
    old.ccm_bins = xas.energy_bins
    v.plot_2d_difference_spectrum(old)
    assert old.difference_spectrum.shape == xas.difference_spectrum.shape


# --- virtual-dataset reader (feature/efficiency-updates) --------------------


def write_joined_run(directory, run=7, parts=3, shots_per_part=50):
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

    # with fork (Linux) the parallel read must match; without it (Windows) it returns {}
    fast = model_run.read_virtual_parallel(path, list(data))
    for key, arr in fast.items():
        np.testing.assert_array_equal(arr, data[key])

    run = model_run.spectroscopy_run(S.make_experiment(tmp_path), 7)
    run.get_run_shot_properties()
    run.load_run_keys(["ipm4/sum", "epix_2/ROI_0_sum"], ["ipm", "epix"])
    assert run.total_shots == 150
    np.testing.assert_array_equal(run.ipm, data["ipm4/sum"])
    np.testing.assert_array_equal(run.epix, data["epix_2/ROI_0_sum"])


def test_virtual_read_skips_plain_datasets(tmp_path):
    S.write_run(tmp_path, 3, n=20)
    with h5py.File(S.run_path(tmp_path, 3), "r") as fh:
        assert model_run._plan_virtual_read(fh, "ipm4/sum") is None


# --- fixes made while integrating the merged branches ------------------------


def rixs_controller(cls, cache_dir):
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
    rixs = rixs_controller(C.RIXSBatchAnalysis_1D, "unused")
    f = rixs.primary_analysis(experiment, 1)
    assert f.epix_ROI_1_simultaneous_laser_reduced_energy_binned.shape == (len(S.ENERGY_SETPOINTS), S.ROWS)
    assert f.epix_ROI_2_xray_not_laser_reduced_energy_binned.shape == (len(S.ENERGY_SETPOINTS), S.ROWS)
    assert not hasattr(f, "time_bins")
    # every laser-on shot that passed the ipm filter lands in some energy bin
    assert f.epix_ROI_1_simultaneous_laser_reduced_bincount.sum() > 0.4 * 1200


def test_rixs_scattering_normalization_no_longer_crashes_on_a_name_error(experiment):
    rixs = rixs_controller(C.RIXSBatchAnalysis_2D, "unused")
    rixs.time_bins = np.arange(-1.0, 9.0, 2.0)
    rixs.scattering = True
    out = rixs.primary_analysis_range(experiment, 1, (0, 599))
    # the synthetic file has no scattering key, so the failure must now be the missing key
    assert isinstance(out, dict) and "component not found" in out["error"]


def test_static_xas_matches_the_1d_energy_controller(experiment):
    static = xas_controller(C.XASBatchAnalysis).primary_analysis_static(experiment, 1)
    energy = xas_controller(C.XASBatchAnalysis_1D_energy)
    energy.primary_analysis_loop(experiment)
    for key in ("epix_simultaneous_laser_energy_binned", "epix_xray_not_laser_energy_binned",
                "ipm_simultaneous_laser_energy_binned", "ipm_xray_not_laser_energy_binned",
                "epix_xray_not_laser_bincount"):
        np.testing.assert_array_equal(getattr(static, key), getattr(energy.analyzed_runs[0], key))


def test_missing_time_axis_raises_a_clear_error(experiment):
    xas = xas_controller(C.XASBatchAnalysis)
    with pytest.raises(ValueError, match="time_bins"):
        xas.primary_analysis_loop(experiment)


def test_shot_batches_cover_every_shot(experiment, tmp_path):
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
    run = type("Run", (), {"update_status": lambda self, msg: None})()
    run.xray = np.ones(5, dtype=int)
    run.ipm = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    XESAnalysis().filter_nan(run, "xray", "ipm")
    np.testing.assert_array_equal(run.xray, [1, 0, 1, 0, 1])


# --- second wave: axes on the parent, cache config, pooled statistics ----------


def test_parallel_range_builds_the_time_axis_on_the_parent(experiment, tmp_path):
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
    xas = xas_controller(C.XASBatchAnalysis)
    xas.energy_bins = S.ENERGY_SETPOINTS[::2]
    f = xas.primary_analysis_static(experiment, 1)
    assert f.epix_xray_not_laser_energy_binned.shape == (6,)
    np.testing.assert_array_equal(f.energy_bins, S.ENERGY_SETPOINTS[::2])


def test_snr_window_keeps_empty_time_bins_nan():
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
