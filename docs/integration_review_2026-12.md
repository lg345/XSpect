# Integration review, December 2026

This page documents the review of the `integration/merge-all-branches` branch, which
merged eleven beamtime and feature branches into master on 2026-12-17, the problems
found, the fixes made, and how everything was tested. It is a point-in-time record;
the behavior it describes is the state of the branch at the end of the review.

## Scope

Branches merged (see the merge commits for the conflict resolutions):
`mfxl1038723`, `xcsx1004021`, `iss32_arbitrary_var_analysis`, `mfx101338925`,
`mfx101344525_gee`, `mfx101259025`, `kb`, `xcs101628926`, `xcs101632226`
(the `ccm` to `energy` rename of the legacy XAS path), `Dent_xcs101940627`
(XES error propagation, per-run result cache, scan-variable batching) and
`feature/efficiency-updates` (parallel reads of LCLS-II virtual datasets).

Relative to master the merge touched the legacy modules `XSpect_Analysis.py`
(+1789 lines), `XSpect_Controller.py` (+1018), `XSpect_PostProcessing.py` (+239),
`XSpect_Visualization.py`, `gui.py`, the YAML-pipeline files `model/run.py`,
`analysis/spectroscopy.py` and `controller/batch_manager.py`, and about 50
notebooks.

## How the branch was verified

Three independent lines of evidence were used.

1. **Test suite.** master and the integration branch were run with the same
   environment (python 3.13, numpy 2.5, h5py 3.16, SciPy 1.18). Both failed the same
   28 tests before any fix, all of them pre-existing (numpy 2.5 incompatibilities,
   stale expectations, stale regression references). The integration branch added 16
   passing tests of its own.
2. **Real data.** Every legacy analysis path was run on real S3DF smalldata on the
   integration branch and on a master worktree, and every binned array was compared.
   In addition, an independent numpy re-implementation (`tests/realdata/ground_truth.py`)
   recomputed the same quantities straight from the HDF5 files. The scripts and the
   data they used are described in `tests/realdata/README.md`.
3. **Adversarial code review.** A multi-agent review covered seven areas of the merged
   code (XES controllers and cache machinery, XAS and RIXS controllers, the cache
   layer, the statistics, the rename and visualization and GUI, post-processing and
   the virtual-dataset reader, and the tests). Each finding was checked by two
   independent verifiers, one by executing a reproduction and one by tracing the code
   and comparing with master. 79 findings were confirmed; every one is either fixed
   below or listed under open items.

### Real-data results

| Analysis | Data | Outcome |
|---|---|---|
| Time-resolved XES, batched (`XESBatchAnalysisRotation`) | xcs101940627 runs 533, 534 (RcoM, delay scans); xcs101941727 run 63 (CooA) | Per-batch time-binned spectra, bin counts and combined laser-on, laser-off and normalized difference spectra bit-identical to master; identical to the ground truth. Cache round trip (`primary_analysis_cached`) identical to the direct pass. |
| Scan-variable XES (`ScanAnalysis_1D_XES`) batched, cached and whole-range | xcs101940627 run 462; xcs101941727 run 25 (lxe_opa scans) | Summed spectra, I0 sums and bin counts match the ground truth to a few 1e-7 relative (float32 summation order); spreads exact for one batch. Cached merge identical to the direct pass. |
| 1D energy XANES (`XASBatchAnalysis_1D_energy`) | xcs101971727 run 13 (Cu K edge, 86 DCCM setpoints at 20 ps) | Identical to master (`XASBatchAnalysis_1D_ccm` with `ccm` aliases) and to the ground truth. |
| 2D time-energy XANES (`XASBatchAnalysis`) | xcs101971727 run 191 (delay scan with 51 setpoints) | Identical to master and to the ground truth; no out-of-range shots in this run. |
| Static XANES on LCLS-II joined smalldata (`XASBatchAnalysis_1D_energy`) | mfx102094727 run 32 (ferricyanide, 16 part files, scanned energy in `epicsUser/mcc_E_setpoint`) | Identical to master except the last energy bin: master silently wrapped 2858 shots whose readback fell below the first setpoint into the last bin, the integration branch drops them. |
| XAS scan-variable analysis (`ScanAnalysis_1D`) | xcs101971727 run 27 (lxe_opa, 21 steps) | Values identical to master; the output key is now `_scanvar_binned` instead of `_energy_binned`, matching `XSpect_XAS_1Dscanvar.ipynb`. |
| YAML pipelines (regression tests) | mfx101080524 runs 237-239 (static XES), mfxl1027922 runs 44-46 (ultrafast XES) | Ultrafast pipeline reproduces all stored references after the two pre-existing fixes below. Static pipeline reproduces everything except the stored 707-pixel spectra, which predate the `rotate_detector` default change to `reshape=False` (704 pixels). |

The only numeric differences between master and the integration branch are the
intended ones: pooled error statistics instead of per-batch standard deviations
added in quadrature, bin counts as long as the bin axis, NaN spread for bins with
fewer than two shots, and shots outside the energy axis dropped instead of wrapped.

### Test suite after the fixes

| Run | Result |
|---|---|
| master, before | 116 passed, 28 failed, 5 skipped |
| integration, before | 132 passed, 28 failed, 5 skipped |
| integration, after | 183 passed, 3 failed (stale static XES references, see open items) |

Twenty-one regression tests were added to `tests/test_legacy_integration.py` for the
fixes below and the review follow-ups.

## Defects introduced by the merge, fixed

**RIXS controllers.** `RIXSBatchAnalysis_2D` and `RIXSBatchAnalysis_1D` (from
`xcs101632226`, marked untested) could not execute: the scattering branch used the
run object before it was created, `energy_binning` was called on an `XESAnalysis`
object that has no such method, the energy bin indices were never split by laser
state, the laser-off spectra in the 2D class were binned with the laser-on indices,
`keys_to_save` named `_time_binned` while the reducers write `_time_energy_binned`
and `_energy_binned` (so the results were purged), the pixel count was read from a
key that does not exist, and `energy_bins` was never set. Both classes now run. A
shared mixin derives one incident-energy axis per run from the whole-run setpoints
so that shot batches of a step scan line up, `RIXSBatchAnalysis_1D` only bins in
time when a time axis is requested, and `XESAnalysis.combine_rixs_batches` sums the
planes over batches with pooled errors.

**Time axis.** The merge changed the `BatchAnalysis` defaults for `mintime`,
`maxtime`, `numpoints` and `time_bins` to None. `XESBatchAnalysis` then crashed in
`np.linspace`, `XASBatchAnalysis` failed with an opaque TypeError, and the
controllers that did build `time_bins` from `mintime`, `maxtime` and `time_step` did
so only inside the Pool workers, leaving the parent object with `time_bins=None`.
The run cache therefore could not see a change of binning (a second
`primary_analysis_cached` with a finer `time_step` reported "using cache" and returned
the old binning), `merge_run_caches` wrote None back, and `post_analysis.noise_floor`
and `XESVisualization.diff_slice` failed. A shared `_resolve_time_bins` helper now
builds the axis or raises a clear error, and `_prepare_runs` builds it on the parent
before dispatch (also inside `primary_analysis_cached` and the parallel loops). The
cache config records `mintime`, `maxtime`, `numpoints`, `time_step`, `start_index`
and `end_index`, so a truncated run can no longer be reused for a full-run request.

**Run cache.** Static (`primary_analysis_static`) and time-resolved analyses of one
run wrote the same cache file; non-default methods now get their own file. A forced
reprocess that lost shot batches silently merged the previous cache; it now raises
with the shortfall. In a fresh kernel every cache was "unusable" because `increment`
is only set once an analysis has run; the cached batch size is now adopted and then
enforced across runs, and `cache_inventory` works without an experiment. Integer and
float axes with identical values no longer count as a configuration difference.

**Statistics.** `pool_batch_statistics` weighted population (ddof=0) batch variances
by n-1, biasing the pooled error low by n/(n-1); the unbiased form (sum of n sigma
squared over sum of n-1) is used now, and 1D keys no longer produce an n by n matrix.
`normalize_xes` without a `_norm_std` key divided the per-shot spread by the row sum,
an error too small by the square root of the shot count; it now uses `_err` when
available. `XASBatchAnalysis.primary_analysis_static` stopped after assigning bin
indices and ignored `energy_bins`; it now produces the same spectra as
`XASBatchAnalysis_1D_energy`. `snr_window` turned empty time bins into zeros and used
a population standard deviation of a handful of points; empty bins stay NaN and the
noise is a sample standard deviation. `noise_floor` and `snr_window` raise a clear
error when the combined keys are missing.

**Visualization and GUI.** `plot_2d_difference_spectrum` passed the object's fixed
`vmin`/`vmax` (plus or minus 0.1) to `contourf` on top of data-derived contour
levels, washing out auto-scaled plots; the levels and colors now follow the call
arguments, else the object's values, else the data. The GUI requested
`combine_spectra(interpolate=True)`, which needs a per-run `energies` attribute no
controller writes and SciPy's removed `interp2d`; `combine_spectra` now falls back to
a direct sum with a message, and the GUI no longer asks for interpolation.

**Notebooks and documentation.** The `ccm` to `energy` rename left twelve
legacy-controller notebooks and `docs/Getting_started_XAS.md` with pre-rename
aliases, attributes, methods and the removed class `XASBatchAnalysis_1D_ccm`; they
were updated (HDF5 key strings such as `epics/ccm_E` are unchanged). The power
titration notebook read `ipm_<arm>_scanvar_reduced`, a key the merged controller does
not produce; it reads `ipm_<arm>_scanvar_binned` now.

## Pre-existing defects fixed along the way

- **Batch boundaries.** `break_into_shot_ranges` produces inclusive `(first, last)`
  ranges while `spectroscopy_run` slices `[start:end)`, so every batch dropped its
  last shot, and `parse_run_shots` counted shots with an exclusive `end_index` so the
  final shot was lost before the ranges were built. Both are fixed; the run cache
  version is now 2 so that caches written before the fix are reprocessed rather than
  mixed with new results.
- `primary_analysis_parallel_loop` passed the experiment both positionally (through
  `imap`) and by keyword and always raised TypeError; the GUI's parallel option and
  `examples/XSpect_Test.ipynb` depended on it. Fixed, and the energy axis a worker
  derives is carried back to the parent.
- The batched YAML pipeline pre-runs the pipeline without detector data to derive
  shared axes. `separate_shots` aborted that pre-pass and `make_energy_axis` invented
  a 100-pixel axis that was then injected into every batch (the cause of the
  ultrafast regression failures). Both steps now return without the detector.
- numpy 2.5: `np.trapz` (visualization), `np.linalg.solve` with a stacked right-hand
  side (`subtract_polynomial_background`) and `int()` on a one-element array
  (regression fixture).
- `reduce_detector_2D` and `reduce_detector_energy_temporal` wrapped energy index -1
  into the last bin and raised on index n; they drop out-of-range shots like
  `reduce_detector_1D`. `XASAnalysis.reduce_detector_temporal` added the detector
  twice and divided by zero counts with `average=True`.
- `filter_nan` referenced an undefined `threshold`; `scattering` had no default on the
  XAS and RIXS controllers; `bin_uniques` kept NaN as a scan setpoint; the energy axis
  was only made when a `crystal_dict` existed, so the `crystal_*` defaults were
  unreachable; `run_shots` and `total_shots` were purged from the batches, which broke
  `aggregate_statistics`.
- Stale test expectations: the CCM step tests expected n+1 bins where master
  deliberately emits n (commit 0c19782), the batch-manager tests expected lists where
  `reconverge_results` sums by design, and `test_run_batched_single_core` asserted on
  `run.results`, which the batch manager never collects.

## Follow-ups from the pull request review

The automated review of pull request #109 raised 19 points; all were addressed
except one that is documented instead.

- **Cache validation** now records the user's shot filters (`user_filters`,
  without the delay-range filters the analyses append themselves) and
  `scattering` for every controller, so changing a filter threshold or the
  normalization channel reprocesses the run. Cache version 3.
- **Cache writing** uses a private temporary file per writer, so two analyses
  caching the same run at once cannot corrupt each other's file.
- **Lost batches** are reported for every submitted run, including a run with no
  surviving batch, so `primary_analysis_cached(force=True)` raises instead of
  merging the previous cache.
- **Static dispatch** (`method=primary_analysis_static` or
  `primary_analysis_static_laser`) no longer requires a time axis.
- **Parallel XAS loops** derive the energy grid from the first run before the
  Pool starts, as the serial loop does, and refuse to combine runs that ended up on
  different grids.
- **Visualization**: `combine_spectra` raises instead of summing when
  interpolation is unavailable and the runs do not share one energy axis, and warns
  when a plain sum would add unrelated energies.
- **Statistics**: `reduce_detector_2D` and `reduce_detector_energy_temporal`
  report NaN spread for single-shot bins; `combine_runs_cumulative` counts the
  pooled laser-off reference once when `average_laser_off=True`.
- **GUI**: `panel serve gui.py` now registers the layout (it only did so for
  `python gui.py`).
- **Notebooks**: `FeNO_RIXS.ipynb` resets its per-run accumulators (the saved per-run
  files used to include every earlier run); the stray XAS plotting cells were removed
  from `FeNO_XES_Analysis_Sample.ipynb`; `XES_power_titration.ipynb` reads the
  retained per-ROI spectra; the three step-by-step XAS debug notebooks pass the
  setpoint array to `energy_binning`; `XSpect_XES_scanvar.ipynb` keeps unpopulated
  scan steps NaN; `raw_analysis.ipynb` lists the smalldata directory and
  de-duplicates setpoints; `examples/XSpect_Test.ipynb` had an unterminated plot call
  (pre-existing) that is now closed. `docs/Getting_started_XAS.md` plots `energy_bins`.
- **Tests**: the virtual-read test requires every key back on fork-capable
  platforms, and seven tests cover the items above.
- **Not changed**: `XSpect_FeFoil.ipynb` reads `epics/dccm_E` instead of
  `epics/ccm_E`. That change came from the xcs101632226 branch (commit 6ff4d43), where
  the experiment used the DCCM, and is kept as the branch author intended.

## Behavior changes to be aware of

- Batched analyses now include the last shot of every batch; sums change by one
  shot per batch relative to earlier results, and version-1 run caches are
  reprocessed on first use.
- Pooled errors (`_summed_laser_on_std`, `_err`, `_normalized_std`,
  `_difference_normalized_std`) grow by roughly the square root of n/(n-1) per batch.
- Shots whose energy readback falls outside the setpoint axis are dropped from the
  2D reductions instead of being added to the last bin.
- `XASVisualization.vmin`/`vmax` default to None (auto-scaled plots); set both to pin
  the color scale.
- Caches of non-default per-batch methods are named `<experiment>_RunNNNN_<method>.pkl`.
- The cache config now includes the user's shot filters and `scattering` (version 3); version-2 caches are reprocessed.

## Open items

- The three failing static XES regression tests compare against references
  generated when `rotate_detector` defaulted to `reshape=True` (707 rows); master now
  keeps 704 rows. Regenerate them with `tests/regression/generate_references.py`
  once the 704-row output is confirmed as the intended one.
- `XESBatchAnalysis` (the non-rotation class) cannot run on master either: it calls
  `reduce_detector_spatial` with an `adu_cutoff` argument that does not exist.
- The `hitfind=True` path of the time-resolved XES analysis drops shots after the ROI
  arrays and timing indices were built and fails with an index mismatch.
- `reduce_detector_2D` and `reduce_detector_energy_temporal` accept `average=True` but
  always store sums; every caller divides signal by I0 so the ratio is unaffected.
- `post_analysis.noise_floor(method='split_half')` measures the noise of a
  laser-off-against-laser-off null difference, not of the pump-probe difference.
- `examples/XSpect_XES_dehe_on_demand_05022025.ipynb` contains unresolved merge
  conflict markers and
  `experiments/mfx102101026/mfx102101026_run9_baseline_speciation.ipynb` is not valid
  JSON; both were already so on master.
- The ultrafast regression tests skip when the mfxl1027922 data is not mounted;
  the skip message now names the real cause when the pipeline fails.
