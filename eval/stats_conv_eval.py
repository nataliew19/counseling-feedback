#!/usr/bin/env python3
import json
import argparse
import numpy as np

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
        'mean_diff_model_minus_ref': float((m - r)[~(np.isnan(m)|np.isnan(r))].mean()) if m.size and r.size else float('nan')
    }
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
