"""
Run the legacy XSpect controllers on real S3DF smalldata and save the binned results
as .npz files, so two checkouts of XSpect (for example a feature branch and master)
can be compared array by array, and either can be compared with the independent
numpy computation in ground_truth.py.

Usage:
    python run_legacy_controllers.py --checkout /path/to/XSpect --label integration \
        --case trxes --runs 533 534 --end-index 5999 --increment 2000 --cores 2

Cases (see docs/integration_review_2026-12.md for the data each one expects):
    trxes       XESBatchAnalysisRotation, batched, on a delay scan (xcs101940627 by default)
    scanvar     ScanAnalysis_1D_XES, batched + cached + whole-range, on an lxe_opa scan
    xas1d       XASBatchAnalysis_1D_energy on a mono energy scan (xcs101971727)
    xas2d       XASBatchAnalysis on a delay scan plus energy scan (xcs101971727 run 191)
    xas_static  XASBatchAnalysis.primary_analysis_static (xcs101971727)
    xasscan     ScanAnalysis_1D on an lxe_opa scan with a 1D PFY signal (xcs101971727)
    mfx_static  XASBatchAnalysis_1D_energy on LCLS-II joined smalldata (mfx102094727)

Environment variables XSPECT_EXP, XSPECT_IPM, XSPECT_IPM_THR and XSPECT_TIME_BINS
override the experiment, normalization key, ipm threshold and time axis of the
XES cases. Results go to --out (default: tests/realdata/out next to this script);
run caches go to --out/work/<label>, never into a checkout.
"""
import argparse, os, sys, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--checkout', default=None, help='XSpect checkout to import (default: the one containing this script)')
p.add_argument('--label', default=None, help='name used in the output filenames (default: the checkout branch name)')
p.add_argument('--out', default=None, help='output directory (default: tests/realdata/out)')
p.add_argument('--case', required=True)
p.add_argument('--runs', type=int, nargs='+')
p.add_argument('--end-index', type=int, default=None)
p.add_argument('--increment', type=int, default=2000)
p.add_argument('--cores', type=int, default=2)
p.add_argument('--tag', default='')
args = p.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(args.checkout or os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
if args.label is None:
    try:
        import subprocess
        args.label = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', '--abbrev-ref', 'HEAD'], text=True).strip().replace('/', '_')
    except Exception:
        args.label = os.path.basename(ROOT)
args.branch = args.label
import matplotlib
matplotlib.use('Agg')
import XSpect.XSpect_Analysis as XA
import XSpect.XSpect_Controller as XC

OUT = os.path.abspath(args.out or os.path.join(HERE, 'out'))
os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(OUT, 'work', args.label)
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)   # run caches (XSpect_processed) land here, never in a checkout

# Before the ccm -> energy rename the controllers read the mono energy under the
# 'ccm' alias and the 1D class was XASBatchAnalysis_1D_ccm; adapt to the checkout.
INTEG = hasattr(XC, 'XASBatchAnalysis_1D_energy')
E = 'energy' if INTEG else 'ccm'                       # alias of the mono energy readback
ESET = 'energy_E_setpoint' if INTEG else 'ccm_E_setpoint'
XAS1D = getattr(XC, 'XASBatchAnalysis_1D_energy', None) or getattr(XC, 'XASBatchAnalysis_1D_ccm')

XTAL = [dict(crystal='LiNbO3', h=2, k=3, l=4, radius=250, detector_distance=44.35),
        dict(crystal='Ge', h=6, k=2, l=0, radius=250, detector_distance=44.85)]
ROIS = [[100, 120], [20, 55]]


def collect(obj, skip=('h5', 'spec_experiment', 'status', 'status_datetime', 'analyzed_runs', 'run_shot_ranges')):
    """Plain arrays/scalars of an object, for np.savez."""
    out = {}
    for name, value in vars(obj).items():
        if name in skip or name.startswith('_'):
            continue
        if isinstance(value, np.ndarray):
            out[name] = value
        elif isinstance(value, (int, float, np.integer, np.floating, bool, np.bool_)):
            out[name] = np.asarray(value)
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (int, float, np.integer, np.floating)) for v in value):
            out[name] = np.asarray(value)
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
            out[name] = np.asarray(value)
        elif isinstance(value, dict) and all(isinstance(v, (int, float, np.integer, np.floating)) for v in value.values()):
            for k, v in value.items():
                out[name + '.' + str(k)] = np.asarray(v)
    return out


def save(name, controller, batches=True):
    data = {}
    for k, v in collect(controller).items():
        data['ctrl/' + k] = v
    if batches:
        for b in getattr(controller, 'analyzed_runs', []):
            tag = 'run%04d_%s_%s' % (int(b.run_number), getattr(b, 'start_index', 0), getattr(b, 'end_index', -1))
            for k, v in collect(b).items():
                data['batch/%s/%s' % (tag, k)] = v
    path = os.path.join(OUT, '%s_%s%s.npz' % (name, args.branch, args.tag))
    np.savez_compressed(path, **data)
    with open(path.replace('.npz', '.status.txt'), 'w') as fh:
        fh.write('\n'.join(str(s) for s in getattr(controller, 'status', [])))
        for b in getattr(controller, 'analyzed_runs', []):
            fh.write('\n\n==== batch run %s %s-%s ====\n' % (b.run_number, getattr(b, 'start_index', 0), getattr(b, 'end_index', -1)))
            fh.write('\n'.join(str(s) for s in getattr(b, 'status', [])))
    print('saved', path, len(data), 'arrays')
    return path


def experiment(hutch, exp_id):
    return XA.spectroscopy_experiment(hutch=hutch, experiment_id=exp_id, lcls_run=int(exp_id[-2:]))


def xes_keys(ipm_key, lxt_key='epics/lxt'):
    return (['epics/ccm_E', 'tt/ttCorr', lxt_key, 'enc/lasDelay', ipm_key, 'tt/AMPL'],
            [E, 'time_tool_correction', 'lxt_ttc', 'encoder', 'ipm', 'time_tool_ampl'])


def configure_xes(ctrl, ipm_key, lxt_key, ipm_threshold):
    keys, names = xes_keys(ipm_key, lxt_key)
    ctrl.key_epix = ['epix_2/ROI_area']
    ctrl.friendly_name_epix = ['epix']
    ctrl.set_key_aliases(keys, names)
    ctrl.use_droplets = False
    ctrl.rois = [list(r) for r in ROIS]
    ctrl.combine_rois = False
    ctrl.adu_cutoff = 3.5
    ctrl.angle = [0, 2]
    ctrl.crystal_dict = XTAL
    ctrl.transpose = False
    ctrl.add_filter('xray', 'ipm', ipm_threshold)
    ctrl.add_filter('simultaneous', 'ipm', ipm_threshold)
    ctrl.add_filter('simultaneous', 'time_tool_ampl', 0.01)
    if args.end_index is not None:
        ctrl.end_index = args.end_index


t0 = time.time()

if args.case == 'trxes':
    # time-resolved XES on a delay scan: XESBatchAnalysisRotation, batched over shots
    hutch, exp_id = 'xcs', os.environ.get('XSPECT_EXP', 'xcs101940627')
    ipm_key = os.environ.get('XSPECT_IPM', 'ipm5/sum')
    ipm_thr = float(os.environ.get('XSPECT_IPM_THR', '100000'))
    tb = os.environ.get('XSPECT_TIME_BINS', '-10,150,2').split(',')
    xp = experiment(hutch, exp_id)
    xes = XC.XESBatchAnalysisRotation()
    configure_xes(xes, ipm_key, 'epics/lxt', ipm_thr)
    xes.mintime, xes.maxtime, xes.time_step = float(tb[0]), float(tb[1]), float(tb[2])
    xes.time_bins = np.arange(xes.mintime, xes.maxtime, xes.time_step)
    if hasattr(xes, 'primary_analysis_cached'):
        xes.sample = 'test_sample'
    xes.runs = list(args.runs)
    xes.primary_analysis_parallel_range(args.cores, xp, increment=args.increment, tasktimeout=3600)
    print('trxes done in %.0f s, %d batches, errors: %s' % (time.time() - t0, len(xes.analyzed_runs),
          [s for s in xes.status if 'Error' in s or 'timed out' in s][:5]))
    save('trxes_%s' % exp_id, xes)
    if hasattr(xes, 'primary_analysis_cached'):
        # cache round trip: everything should come back from disk and match
        t1 = time.time()
        xes2 = XC.XESBatchAnalysisRotation()
        configure_xes(xes2, ipm_key, 'epics/lxt', ipm_thr)
        xes2.mintime, xes2.maxtime, xes2.time_step = xes.mintime, xes.maxtime, xes.time_step
        xes2.time_bins = np.arange(xes2.mintime, xes2.maxtime, xes2.time_step)
        xes2.sample = 'test_sample'
        xes2.runs = list(args.runs)
        xes2.primary_analysis_cached(args.cores, xp, args.increment, tasktimeout=3600)
        print('cached pass in %.0f s; cached messages: %s' % (time.time() - t1, [s for s in xes2.status if 'cache' in s.lower()][:6]))
        path = os.path.join(OUT, 'trxes_%s_%s_cached.npz' % (exp_id, args.branch))
        np.savez_compressed(path, **{'ctrl/' + k: v for k, v in collect(xes2).items()},
                            **{('batch/run%04d_%s_%s/%s' % (int(b.run_number), getattr(b, 'start_index', 0), getattr(b, 'end_index', -1), k)): v
                               for b in xes2.analyzed_runs for k, v in collect(b).items()})
        print('saved', path)

elif args.case == 'scanvar':
    # scan-variable XES (lxe_opa power scan): ScanAnalysis_1D_XES
    hutch, exp_id = 'xcs', os.environ.get('XSPECT_EXP', 'xcs101940627')
    ipm_key = os.environ.get('XSPECT_IPM', 'ipm4/sum')
    xp = experiment(hutch, exp_id)
    run = args.runs[0]

    def make():
        sc = XC.ScanAnalysis_1D_XES()
        keys, names = xes_keys(ipm_key, 'epics/lxt')
        sc.key_epix = ['epix_2/ROI_area']
        sc.friendly_name_epix = ['epix']
        sc.set_key_aliases(keys, names)
        sc.use_droplets = False
        sc.scattering = False
        sc.rois = [list(r) for r in ROIS]
        sc.combine_rois = False
        sc.adu_cutoff = 3.5
        sc.angle = [0, 2]
        sc.crystal_dict = XTAL
        sc.transpose = False
        if args.end_index is not None:
            sc.end_index = args.end_index
        sc.runs = [run]
        return sc

    if hasattr(XC.ScanAnalysis_1D_XES, 'primary_analysis_cached'):
        sc = make()
        sc.primary_analysis_parallel_range(args.cores, xp, increment=args.increment, tasktimeout=3600)
        print('scanvar batched done in %.0f s, %d batches, errors: %s' % (time.time() - t0, len(sc.analyzed_runs),
              [s for s in sc.status if 'Error' in s or 'timed out' in s][:5]))
        save('scanvar_%s_batched' % exp_id, sc)
        t1 = time.time()
        sc3 = make()
        sc3.primary_analysis_cached(args.cores, xp, args.increment, tasktimeout=3600)
        print('scanvar cached pass in %.0f s: %s' % (time.time() - t1, [s for s in sc3.status if 'cache' in s.lower()][:6]))
        save('scanvar_%s_cached' % exp_id, sc3)
    # one unbatched pass over the same shot range (both branches support this)
    t1 = time.time()
    sc2 = make()
    f = sc2.primary_analysis(xp, run)
    sc2.analyzed_runs = [f]
    print('scanvar whole-range pass in %.0f s' % (time.time() - t1))
    save('scanvar_%s_whole' % exp_id, sc2)

elif args.case in ('xas1d', 'xas2d', 'xas_static'):
    hutch, exp_id = 'xcs', os.environ.get('XSPECT_EXP', 'xcs101971727')
    xp = experiment(hutch, exp_id)
    keys = ['epicsUser/dccm_E', 'epicsUser/dccm_E_setpoint', 'tt/ttCorr', 'epics/diff_zs', 'enc/lasDelay', 'ipm4/sum', 'tt/AMPL', 'epix_2/ROI_sum']
    names = [E, ESET, 'time_tool_correction', 'lxt_ttc', 'encoder', 'ipm', 'time_tool_ampl', 'epix']
    # epics/diff_zs is identically zero in this experiment: it stands in for the absent per-shot lxt key
    ipm_thr = float(os.environ.get('XSPECT_IPM_THR', '2000'))
    if args.case == 'xas1d':
        xas = XAS1D()
    elif args.case == 'xas2d':
        xas = XC.XASBatchAnalysis()
        xas.mintime, xas.maxtime, xas.time_step = -0.2, 2.0, 0.2
        xas.time_bins = np.arange(xas.mintime, xas.maxtime + xas.time_step / 2, xas.time_step)
        xas.numpoints = len(xas.time_bins)
    else:
        xas = XC.XASBatchAnalysis()
    xas.set_key_aliases(keys, names)
    xas.scattering = False
    xas.add_filter('xray', 'ipm', ipm_thr)
    xas.add_filter('simultaneous', 'ipm', ipm_thr)
    xas.runs = list(args.runs)
    if args.case == 'xas_static':
        f = xas.primary_analysis_static(xp, args.runs[0])
        xas.analyzed_runs = [f]
    else:
        xas.primary_analysis_loop(xp)
    print('%s done in %.0f s' % (args.case, time.time() - t0))
    save('%s_%s' % (args.case, exp_id), xas)

elif args.case == 'mfx_static':
    # static XANES at MFX on LCLS-II joined (virtual dataset) smalldata
    hutch, exp_id = 'mfx', 'mfx102094727'
    xp = experiment(hutch, exp_id)
    # the DCCM PVs are constant in these runs; the scan moved the seeded FEL energy (MCC), in eV
    keys = ['epicsUser/mcc_E_readback', 'epicsUser/mcc_E_setpoint', 'MfxDg2BmMon/totalIntensityJoules', 'epix100_0/droplet_nDroplets']
    names = [E, ESET, 'ipm', 'epix']
    xas = XAS1D()
    xas.set_key_aliases(keys, names)
    xas.scattering = False
    xas.add_filter('xray', 'ipm', float(os.environ.get('XSPECT_IPM_THR', '0')))
    xas.runs = list(args.runs)
    xas.primary_analysis_loop(xp)
    print('mfx_static done in %.0f s' % (time.time() - t0))
    save('mfx_static_%s' % exp_id, xas)
    if hasattr(XC.XASBatchAnalysis, 'primary_analysis_static'):
        xs = XC.XASBatchAnalysis()
        xs.set_key_aliases(keys, names)
        xs.scattering = False
        xs.add_filter('xray', 'ipm', float(os.environ.get('XSPECT_IPM_THR', '0')))
        f = xs.primary_analysis_static(xp, args.runs[0])
        xs.analyzed_runs = [f]
        save('mfx_static_method_%s' % exp_id, xs)
elif args.case == 'xasscan':
    # XAS-style scan-variable analysis (ScanAnalysis_1D) on an lxe_opa scan with a 1D PFY signal
    hutch, exp_id = 'xcs', 'xcs101971727'
    xp = experiment(hutch, exp_id)
    keys = ['epicsUser/dccm_E', 'epicsUser/dccm_E_setpoint', 'tt/ttCorr', 'epics/diff_zs', 'enc/lasDelay', 'ipm4/sum', 'tt/AMPL', 'epix_2/ROI_sum']
    names = [E, ESET, 'time_tool_correction', 'lxt_ttc', 'encoder', 'ipm', 'time_tool_ampl', 'epix']
    sc = XC.ScanAnalysis_1D()
    sc.set_key_aliases(keys, names)
    sc.scattering = False
    sc.runs = list(args.runs)
    sc.primary_analysis_loop(xp)
    print('xasscan done in %.0f s' % (time.time() - t0))
    save('xasscan_%s' % exp_id, sc)
else:
    raise SystemExit('unknown case')
