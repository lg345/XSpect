# Real-data comparison tools

These scripts are not collected by pytest. They run the legacy XSpect controllers on
S3DF smalldata, save every binned array, and compare the results between two
checkouts of XSpect or against an independent numpy re-implementation that shares
no code with the package. They were written for the review of the
`integration/merge-all-branches` branch (see `docs/integration_review_2026-12.md`)
and are kept so the same checks can be repeated after future merges.

| Script | Purpose |
|---|---|
| `run_legacy_controllers.py` | Runs one analysis case (`trxes`, `scanvar`, `xas1d`, `xas2d`, `xas_static`, `xasscan`, `mfx_static`) from a given checkout and writes `<case>_<experiment>_<label>.npz` plus a `.status.txt` with the controller and batch status logs. |
| `ground_truth.py` | Recomputes the same quantities (shot masks, filters, ADU cut, rotation, time or scan or energy binning, sums, counts, per-shot spreads) directly from the HDF5 file with numpy and SciPy only. |
| `compare_results.py` | Compares two `.npz` files key by key and reports equal arrays, differences with their magnitude, NaN mismatches and shape mismatches. Pre-rename `ccm` key names are normalized to `energy` names. |

## Typical session

```bash
cd /path/to/XSpect
# integration branch (this checkout)
python tests/realdata/run_legacy_controllers.py --case trxes --runs 533 534 \
    --end-index 5999 --increment 2000 --cores 2 --out /scratch/realdata
# a second checkout, for example master
git worktree add /scratch/xspect_master origin/master
python tests/realdata/run_legacy_controllers.py --checkout /scratch/xspect_master --label master \
    --case trxes --runs 533 534 --end-index 5999 --increment 2000 --cores 2 --out /scratch/realdata
# independent recomputation of the first batch (shots 0-1999 inclusive)
python tests/realdata/ground_truth.py --case trxes --exp xcs101940627 --run 533 \
    --start 0 --end 2000 --out /scratch/realdata
# compare
python tests/realdata/compare_results.py /scratch/realdata/trxes_xcs101940627_integration_merge-all-branches.npz \
    /scratch/realdata/trxes_xcs101940627_master.npz batch/
```

Expected outcome between checkouts that only differ in error statistics: every
`*_time_binned`, `*_bincount` and `*_summed_laser_on/off` array equal, differences
confined to `*_std`, `*_err`, `*_norm_std` and `*_normalized_std` keys. Expected
outcome against the ground truth: sums equal to a few 1e-7 relative (float32
summation order) and counts, spreads and errors equal exactly for a single batch.
Pooled spreads over several batches legitimately differ from a whole-range spread
because pooling within batches excludes batch-to-batch drift.

## Data used in December 2026

| Case | Experiment | Runs | Notes |
|---|---|---|---|
| `trxes` | xcs101940627 | 533, 534 | delay scans, ePix100 ROI_area 700 x 150, ipm5, time bins -10 to 150 ps step 2 |
| `trxes` | xcs101941727 | 63 | delay scan -1 to 10 ps, ipm4, time bins -1.5 to 10.5 ps step 0.5 |
| `scanvar` | xcs101940627 | 462 | lxe_opa 0.5 to 5.0 in 10 steps; first 8000 shots cover two setpoints |
| `scanvar` | xcs101941727 | 25 | lxe_opa scan, first 8000 shots |
| `xas1d` | xcs101971727 | 13 | 86 DCCM setpoints at 20 ps, PFY signal `epix_2/ROI_sum` |
| `xas2d` | xcs101971727 | 191 | encoder delay scan -0.2 to 2 ps with 51 DCCM setpoints |
| `xas_static` | xcs101971727 | 13 | new static method, compared with `xas1d` |
| `xasscan` | xcs101971727 | 27 | lxe_opa scan, 21 steps, 1D signal |
| `mfx_static` | mfx102094727 | 32 | LCLS-II joined smalldata (16 part files per run); the scanned energy is `epicsUser/mcc_E_setpoint` in eV, the DCCM PVs are constant |

The XCS 2D case needs a per-shot laser delay key for the `lxt_ttc` alias; those runs
have none, so the identically zero `epics/diff_zs` channel stands in and the delay is
the encoder plus time-tool correction.
