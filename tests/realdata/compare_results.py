"""
Compare two .npz result files from run_legacy_controllers.py or ground_truth.py key by
key, reporting arrays that are equal, equal to 1e-9 relative, different (with the
largest absolute and relative difference and the number of NaN mismatches), or of
different shape. Pre-rename ccm key names are normalized to the energy names so a
checkout from before xcs101632226 can be compared with one from after it.

Usage: python compare_results.py A.npz B.npz [key_prefix] [--batch=<run0533_0_2000>]

When one file holds controller results (keys batch/<tag>/...) and the other a
ground-truth file (bare keys), the batch selected by --batch (or the only batch
present) is compared against the bare keys.
"""
import sys, numpy as np

def norm(k):
    return (k.replace('_ccm_binned', '_energy_binned').replace('ccm_bins', 'energy_bins')
             .replace('ccm_energies', 'energies').replace('ccm_bin_indices', 'energy_bin_indices')
             .replace('/ccm', '/energy').replace('_ccm_', '_energy_'))

def load(p):
    d = dict(np.load(p, allow_pickle=True))
    return {norm(k): v for k, v in d.items()}

args = [x for x in sys.argv[1:] if not x.startswith('--batch')]
batch_tag = next((x.split('=', 1)[1] for x in sys.argv[1:] if x.startswith('--batch=')), None)
a_path, b_path = args[0], args[1]
prefix = args[2] if len(args) > 2 else ''
a, b = load(a_path), load(b_path)


def strip_batch(d, tag):
    """Map one batch's 'batch/<tag>/<key>' entries onto bare keys, as ground_truth.py writes them."""
    tags = sorted({k.split('/')[1] for k in d if k.startswith('batch/')})
    if not tags:
        return d
    if tag is None:
        if len(tags) != 1:
            sys.exit('file has several batches %s: pass --batch=<tag> to pick one' % tags)
        tag = tags[0]
    return {k[len('batch/%s/' % tag):]: v for k, v in d.items() if k.startswith('batch/%s/' % tag)}


# a controller result compared with a ground-truth file: compare the matching batch
a_has, b_has = any(k.startswith('batch/') for k in a), any(k.startswith('batch/') for k in b)
if a_has != b_has:
    a, b = (strip_batch(a, batch_tag) if a_has else a), (strip_batch(b, batch_tag) if b_has else b)
    prefix = ''
ka = {k for k in a if k.startswith(prefix)}; kb = {k for k in b if k.startswith(prefix)}
print('A:', a_path); print('B:', b_path)
print('keys only in A: %d, only in B: %d, shared: %d' % (len(ka - kb), len(kb - ka), len(ka & kb)))
only_a = sorted(ka - kb); only_b = sorted(kb - ka)
if only_a: print('  only A:', only_a[:40])
if only_b: print('  only B:', only_b[:40])
n_equal = n_close = n_diff = n_shape = 0
for k in sorted(ka & kb):
    x, y = a[k], b[k]
    if x.dtype.kind in 'US' or y.dtype.kind in 'US' or x.dtype == object or y.dtype == object:
        same = np.array_equal(x, y)
        if not same: print('  DIFF (text) %s: %s vs %s' % (k, x, y)); n_diff += 1
        else: n_equal += 1
        continue
    if x.shape != y.shape:
        print('  SHAPE %s: %s vs %s' % (k, x.shape, y.shape)); n_shape += 1; continue
    x = x.astype(float); y = y.astype(float)
    both_nan = np.isnan(x) & np.isnan(y)
    if np.array_equal(x[~both_nan], y[~both_nan]):
        n_equal += 1; continue
    nan_mismatch = int(np.sum(np.isnan(x) != np.isnan(y)))
    fin = ~(np.isnan(x) | np.isnan(y))
    if fin.any():
        diff = np.abs(x[fin] - y[fin]); scale = np.maximum(np.abs(x[fin]), np.abs(y[fin]))
        rel = np.max(diff / np.where(scale > 0, scale, 1))
        if rel < 1e-9 and nan_mismatch == 0:
            n_close += 1; continue
        print('  DIFF %s: max abs %.4g, max rel %.4g, nan-mismatch %d, |A| mean %.4g' % (k, diff.max(), rel, nan_mismatch, np.nanmean(np.abs(x))))
    else:
        print('  DIFF %s: no finite overlap, nan-mismatch %d' % (k, nan_mismatch))
    n_diff += 1
print('equal %d, close %d, different %d, shape mismatch %d' % (n_equal, n_close, n_diff, n_shape))
