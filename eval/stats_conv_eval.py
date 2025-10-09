#!/usr/bin/env python3
import json
import argparse
import numpy as np

# Optional SciPy for p-values
try:
    from scipy import stats as sp_stats
except Exception:
    sp_stats = None

def safe_get_final_score(obj):
    if not isinstance(obj, dict):
        return np.nan
    rub = obj.get('rubric_evaluation')
    val = None
    if isinstance(rub, dict):
        val = rub.get('final_score') or rub.get('Final_score')
    if val is None:
        val = obj.get('final_score') or obj.get('Final_score')
    try:
        return float(val)
    except Exception:
        return np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    args = p.parse_args()

    data = json.load(open(args.input))
    m = []
    r = []
    for item in data:
        m.append(safe_get_final_score(item.get('model_response', {})))
        r.append(safe_get_final_score(item.get('reference_response', {})))

    m = np.array(m, dtype=float)
    r = np.array(r, dtype=float)

    # Keep only pairs where both present
    mask = ~np.isnan(m) & ~np.isnan(r)
    mp = m[mask]
    rp = r[mask]
    d = mp - rp

    def stats(arr):
        arr = arr[~np.isnan(arr)]
        return dict(
            n=int(arr.size),
            mean=float(arr.mean()) if arr.size else float('nan'),
            median=float(np.median(arr)) if arr.size else float('nan'),
            std=float(arr.std(ddof=1)) if arr.size>1 else float('nan'),
            min=float(arr.min()) if arr.size else float('nan'),
            max=float(arr.max()) if arr.size else float('nan'),
        )

    out = {
        'model_stats': stats(m),
        'reference_stats': stats(r),
        'paired_samples': int(mask.sum()),
        'mean_diff_model_minus_ref': float(d.mean()) if d.size else float('nan')
    }

    # Paired t-test
    if d.size > 1:
        # Compute t-stat manually
        d_mean = float(d.mean())
        d_std = float(d.std(ddof=1)) if d.size > 1 else float('nan')
        t_stat = d_mean / (d_std / np.sqrt(d.size)) if d.size > 1 and d_std > 0 else float('nan')
        out['paired_t_test'] = {'t_stat': t_stat, 'df': int(d.size - 1)}
        if sp_stats is not None and np.isfinite(t_stat):
            t_res = sp_stats.ttest_rel(mp, rp, nan_policy='omit')
            out['paired_t_test'].update({'p_value': float(t_res.pvalue)})
        else:
            out['paired_t_test'].update({'p_value': None, 'note': 'Install scipy for p-value'})

        # Wilcoxon signed-rank (optional)
        if sp_stats is not None:
            try:
                w_stat, w_p = sp_stats.wilcoxon(mp, rp, zero_method='wilcox', alternative='two-sided', method='approx')
                out['wilcoxon'] = {'stat': float(w_stat), 'p_value': float(w_p)}
            except Exception:
                out['wilcoxon'] = {'stat': None, 'p_value': None}
    else:
        out['paired_t_test'] = {'t_stat': None, 'df': None, 'p_value': None}

    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
