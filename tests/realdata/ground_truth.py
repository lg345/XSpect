"""
Independent numpy re-implementation of what the legacy controllers compute, straight
from the smalldata HDF5 file, so a checkout can be checked against something that
shares no code with it. Saves arrays named like the controller output keys.

Usage:
    python ground_truth.py --case trxes --exp xcs101940627 --run 533 --start 0 --end 2000
    python ground_truth.py --case scanvar --exp xcs101940627 --run 462 --start 0 --end 8000 --scan-end 8000
    python ground_truth.py --case xas1d --exp xcs101971727 --run 13
    python ground_truth.py --case xas2d --exp xcs101971727 --run 191

--start/--end select the shot slice [start, end) exactly as the controllers slice it;
--scan-end is the slice used for the scan setpoints of a whole run. The same
XSPECT_IPM, XSPECT_IPM_THR and XSPECT_TIME_BINS variables as run_legacy_controllers.py
apply. Output goes to --out (default: tests/realdata/out).
"""
import argparse, os, numpy as np, h5py
from scipy.ndimage import rotate

p = argparse.ArgumentParser()
p.add_argument('--case', required=True, choices=['trxes', 'xas1d', 'scanvar', 'xas2d'])
p.add_argument('--exp', default='xcs101940627')
p.add_argument('--run', type=int, required=True)
p.add_argument('--start', type=int, default=0)
p.add_argument('--end', type=int, default=None)        # exclusive, as the controllers slice
p.add_argument('--scan-end', type=int, default=None)   # exclusive end used for the scan setpoints
p.add_argument('--out', default=None)
args = p.parse_args()
OUT = os.path.abspath(args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
os.makedirs(OUT, exist_ok=True)
hutch = args.exp[:3]
path = '/sdf/data/lcls/ds/%s/%s/hdf5/smalldata/%s_Run%04d.h5' % (hutch, args.exp, args.exp, args.run)
sl = slice(args.start, args.end)


def center_binning(vals, bins):
    addon = (bins[-1] - bins[-2]) / 2
    ex = np.append(bins, bins[-1] + addon)
    cen = np.empty_like(ex)
    for i in range(bins.shape[0]):
        if i == 0:
            cen[i] = ex[i] - (ex[i + 1] - ex[i]) / 2
        else:
            cen[i] = ex[i] - (ex[i] - ex[i - 1]) / 2
            cen[-1] = ex[-1]
    return cen, np.digitize(vals, cen) - 1


def filt(mask, vals, thr):
    nan = np.isnan(vals)
    if isinstance(thr, (int, float)):
        return mask * (vals > thr) * (~nan)
    return mask * (vals > thr[0]) * (vals < thr[1]) * (~nan)


def binned_sum(spectra, idx, n_bins):
    """sum, count, per-shot std (NaN below 2 shots), err = std*sqrt(n); in-range indices only"""
    ok = (idx >= 0) & (idx < n_bins)
    spectra, idx = spectra[ok], idx[ok]
    out = np.zeros((n_bins,) + spectra.shape[1:])
    np.add.at(out, idx, spectra)
    counts = np.bincount(idx, minlength=n_bins)[:n_bins]
    std = np.full_like(out, np.nan)
    for i in range(n_bins):
        if counts[i] > 1:
            std[i] = np.nanstd(spectra[idx == i], axis=0)
    err = std * np.sqrt(np.where(counts > 0, counts, np.nan)).reshape((n_bins,) + (1,) * (out.ndim - 1))
    return out, counts, std, err


def energy_axis(npix, A, R, d, mm=0.05):
    gl = np.arange(npix) * mm
    ll = gl / 2.0 - (np.amax(gl) - np.amin(gl)) / 4.0
    return 12398.42 / (2.0 * d * np.sin(np.arctan(R / (ll + A))))


def dspacing(crystal, h, k, l):
    # from XSpect.XSpect_Analysis.vonHamos: cubic a for Ge, hexagonal for LiNbO3
    if crystal == 'Ge':
        a = 5.65774
        return a / np.sqrt(h * h + k * k + l * l)
    if crystal == 'LiNbO3':
        a, c = 5.148, 13.863
        return 1.0 / np.sqrt(4.0 / 3.0 * (h * h + h * k + k * k) / a ** 2 + l * l / c ** 2)
    raise ValueError(crystal)


res = {}
with h5py.File(path, 'r') as fh:
    xray = np.array(fh['lightStatus/xray'][sl])
    laser = np.array(fh['lightStatus/laser'][sl])
    simultaneous = np.logical_and(xray, laser)
    n = xray.shape[0]
    res['n_shots'] = np.asarray(n)

    if args.case in ('trxes', 'scanvar'):
        ipm_key = os.environ.get('XSPECT_IPM', 'ipm5/sum' if args.exp == 'xcs101940627' and args.case == 'trxes' else 'ipm4/sum')
        ipm = np.array(fh[ipm_key][sl]); tt = np.array(fh['tt/ttCorr'][sl]); lxt = np.array(fh['epics/lxt'][sl])
        enc = np.array(fh['enc/lasDelay'][sl]); ampl = np.array(fh['tt/AMPL'][sl])
        rois = [[100, 120], [20, 55]]; angles = [0, 2]; adu = 3.5
        xtal = [('LiNbO3', 2, 3, 4, 250, 44.35), ('Ge', 6, 2, 0, 250, 44.85)]
        frames = fh['epix_2/ROI_area'][sl, :, :]
        if args.case == 'trxes':
            tb = [float(x) for x in os.environ.get('XSPECT_TIME_BINS', '-10,150,2').split(',')]
            bins = np.arange(tb[0], tb[1], tb[2])
            ipm_thr = float(os.environ.get('XSPECT_IPM_THR', '100000'))
            delays = lxt * 1e12 + enc + tt
            cen, idx = center_binning(delays, bins)
            xm = filt(filt(xray.copy(), ipm, ipm_thr), delays, (cen.min(), cen.max()))
            sm = filt(filt(filt(simultaneous.copy(), ipm, ipm_thr), ampl, 0.01), delays, (cen.min(), cen.max()))
            on_sel = (sm * laser).astype(bool); off_sel = (xm * np.logical_not(laser)).astype(bool)
            res['time_bins'] = bins
            for r, (roi, ang, xt) in enumerate(zip(rois, angles, xtal), start=1):
                d = frames[:, :, roi[0]:roi[1]].astype(np.float32)
                d = d * (d > adu)
                if ang != 0:
                    d = rotate(d, angle=ang, axes=[1, 2])
                for sel, idxsel, arm in ((on_sel, idx[on_sel], 'simultaneous_laser'), (off_sel, idx[off_sel], 'xray_not_laser')):
                    spec = np.flip(np.nansum(d[sel], axis=-1), axis=1)
                    s, c, sd, er = binned_sum(spec, idxsel, len(bins))
                    base = 'epix_ROI_%d_%s_reduced' % (r, arm)
                    res[base + '_time_binned'] = s; res[base + '_bincount'] = c; res[base + '_std'] = sd; res[base + '_err'] = er
                    # spread of area-normalized per-shot spectra
                    area = np.nansum(spec, axis=1); normed = spec / np.where(area != 0, area, np.nan)[:, None]
                    ns = np.full((len(bins), spec.shape[1]), np.nan)
                    for i in range(len(bins)):
                        m = idxsel == i
                        if m.sum() > 1:
                            ns[i] = np.nanstd(normed[m], axis=0)
                    res[base + '_norm_std'] = ns
                res['epix_ROI_%d_energy' % r] = energy_axis(d.shape[1], xt[5], xt[4], dspacing(*xt[:4]))
        else:
            scan_sl = slice(0, args.scan_end)
            scan_all = np.array(fh['scan/var0'][scan_sl]); setpoints = np.unique(scan_all[np.isfinite(scan_all)])
            scan = np.array(fh['scan/var0'][sl])
            if len(setpoints) == 1:
                idx = np.where(np.isclose(scan, setpoints[0]), 0, -1)
            else:
                _, idx = center_binning(scan, setpoints); idx[(idx < 0) | (idx >= len(setpoints))] = -1
            idx[~np.isfinite(scan)] = -1
            res['scanvar_bins'] = setpoints; res['scanvar_indices'] = idx
            on_sel = np.logical_and(simultaneous, laser); off_sel = np.logical_and(xray, np.logical_not(laser))
            for sel, arm in ((on_sel, 'simultaneous_laser'), (off_sel, 'xray_not_laser')):
                s, c, _, _ = binned_sum(ipm[sel], idx[sel], len(setpoints))
                res['ipm_%s_scanvar_binned' % arm] = s; res['ipm_%s_bincount' % arm] = c
            for r, (roi, ang, xt) in enumerate(zip(rois, angles, xtal), start=1):
                d = frames[:, :, roi[0]:roi[1]].astype(np.float32)
                d = d * (d > adu)
                if ang != 0:
                    d = rotate(d, angle=ang, axes=[1, 2])
                for sel, arm in ((on_sel, 'simultaneous_laser'), (off_sel, 'xray_not_laser')):
                    spec = np.flip(np.nansum(d[sel], axis=-1), axis=1)   # per-shot spatially reduced spectra
                    s, c, sd, er = binned_sum(spec, idx[sel], len(setpoints))
                    base = 'epix_ROI_%d_%s_scanvar_reduced' % (r, arm)
                    res[base + '_reduced'] = s; res[base + '_bincount'] = c
                    res[base + '_reduced_spectrum_std'] = sd
                    er2 = er.copy(); er2[c < 2] = np.nan
                    res[base + '_reduced_std'] = er2
                res['epix_ROI_%d_energy' % r] = energy_axis(d.shape[1], xt[5], xt[4], dspacing(*xt[:4]))

    elif args.case in ('xas1d', 'xas2d'):
        ipm = np.array(fh['ipm4/sum'][sl]); epix = np.array(fh['epix_2/ROI_sum'][sl])
        energy = np.array(fh['epicsUser/dccm_E'][sl]); setp = np.array(fh['epicsUser/dccm_E_setpoint'][sl])
        ipm_thr = float(os.environ.get('XSPECT_IPM_THR', '2000'))
        ebins = np.unique(setp)
        _, eidx = center_binning(energy, ebins)
        xm = filt(xray.copy(), ipm, ipm_thr); sm = filt(simultaneous.copy(), ipm, ipm_thr)
        res['energy_bins'] = ebins
        if args.case == 'xas1d':
            on_sel = (sm * laser).astype(bool); off_sel = (xm * np.logical_not(laser)).astype(bool)
            for sel, arm in ((on_sel, 'simultaneous_laser'), (off_sel, 'xray_not_laser')):
                for name, arr in (('epix', epix), ('ipm', ipm)):
                    s, c, sd, _ = binned_sum(arr[sel], eidx[sel], len(ebins))
                    res['%s_%s_energy_binned' % (name, arm)] = s; res['%s_%s_bincount' % (name, arm)] = c; res['%s_%s_std' % (name, arm)] = sd
        else:
            tt = np.array(fh['tt/ttCorr'][sl]); enc = np.array(fh['enc/lasDelay'][sl])
            tbins = np.arange(-0.2, 2.0 + 0.1, 0.2)
            delays = 0.0 * 1e12 + enc + tt
            tcen, tidx = center_binning(delays, tbins)
            xm = filt(xm, delays, (tcen.min(), tcen.max())); sm = filt(sm, delays, (tcen.min(), tcen.max()))
            on_sel = (sm * laser).astype(bool); off_sel = (xm * np.logical_not(laser)).astype(bool)
            res['time_bins'] = tbins
            for sel, arm in ((on_sel, 'simultaneous_laser'), (off_sel, 'xray_not_laser')):
                for name, arr in (('epix', epix), ('ipm', ipm)):
                    ti, ei, a = tidx[sel], eidx[sel], arr[sel]
                    out = np.zeros((len(tbins), len(ebins))); cnt = np.zeros_like(out)
                    ok = (ti >= 0) & (ti < len(tbins)) & (ei >= 0) & (ei < len(ebins))
                    np.add.at(out, (ti[ok], ei[ok]), a[ok]); np.add.at(cnt, (ti[ok], ei[ok]), 1)
                    res['%s_%s_time_energy_binned' % (name, arm)] = out; res['%s_%s_bincount' % (name, arm)] = cnt
                    res['%s_%s_n_out_of_range' % (name, arm)] = np.asarray(int((~ok).sum()))

out = os.path.join(OUT, 'gt_%s_%s_run%04d_%s_%s.npz' % (args.case, args.exp, args.run, args.start, args.end))
np.savez_compressed(out, **res)
print('saved', out, sorted(res)[:8], '...')
