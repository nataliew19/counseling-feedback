#!/usr/bin/env python3
"""
Plot comparison of model vs reference final scores from a conv eval JSON.

Usage:
python eval/plot_conv_eval.py --input eval/conv1_eval.json --output eval/conv1_eval_comparison.png
"""

import json
import argparse
import os
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import numpy as np


def safe_get_final_score(obj: Dict[str, Any]) -> float:
    # Try nested rubric_evaluation.final_score first
    val = None
    if isinstance(obj, dict):
        rub = obj.get('rubric_evaluation')
        if isinstance(rub, dict):
            val = rub.get('final_score') or rub.get('Final_score')
        if val is None:
            val = obj.get('final_score') or obj.get('Final_score')
    try:
        return float(val)
    except Exception:
        return float('nan')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Path to conv eval JSON file')
    parser.add_argument('--output', required=True, help='Path to save plot PNG')
    args = parser.parse_args()

    with open(args.input, 'r') as f:
        data: List[Dict[str, Any]] = json.load(f)

    model_scores: List[float] = []
    reference_scores: List[float] = []
    labels: List[str] = []

    for i, item in enumerate(data):
        model = item.get('model_response', {})
        ref = item.get('reference_response', {})
        m = safe_get_final_score(model)
        r = safe_get_final_score(ref)
        model_scores.append(m)
        reference_scores.append(r)
        # Use helper_index if present, otherwise index
        lbl = str(item.get('helper_index', i))
        labels.append(lbl)

    x = np.arange(len(labels))
    width = 0.38

    plt.figure(figsize=(14, 6))
    plt.bar(x - width/2, model_scores, width=width, label='Model', alpha=0.8)
    plt.bar(x + width/2, reference_scores, width=width, label='Reference (GPT)', alpha=0.8)

    plt.xticks(x, labels, rotation=0)
    plt.xlabel('helper_index')
    plt.ylabel('Final score')
    plt.title('Model vs Reference Final Scores')
    plt.ylim(0, max([s for s in model_scores + reference_scores if not np.isnan(s)] + [10]) * 1.1)
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    plt.savefig(args.output, dpi=200, bbox_inches='tight')
    print(f"Saved plot to {args.output}")


if __name__ == '__main__':
    main()
