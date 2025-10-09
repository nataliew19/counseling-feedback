#!/usr/bin/env python3
"""
Create comparison files that include:
- prompt (from model generations)
- model_response: the 'chosen' response from model_training/data/content.json that matches the prompt
- reference_response: the GPT annotation from gpt-5-mini_conv_* matched by helper_index

Usage:
python create_prompt_comparison_from_chosen.py \
  --model-file output/feedback_qesconv_sft_model_generations_0_sft_model_probs.json \
  --gpt-file output/gpt-5-mini_conv_1 \
  --content-file model_training/data/content.json \
  --output-file prompt_comparison_chosen_conv1.json \
  --max-samples 100 \
  --helper-index 0
"""

import json
import argparse
import os
from typing import Dict, Any, List, Optional
from collections import defaultdict


def load_content_chosen_map(content_file: str) -> Dict[str, Dict[str, Any]]:
    """Build a mapping from exact prompt string to its first 'chosen' output object.
    If multiple outputs exist, take the first 'chosen'.
    """
    with open(content_file, 'r') as f:
        data = json.load(f)
    prompt_to_chosen: Dict[str, Dict[str, Any]] = {}
    for item in data:
        prompt = item.get('prompt', '')
        outputs = item.get('output', [])
        chosen_obj = None
        for out in outputs:
            if 'chosen' in out and isinstance(out['chosen'], dict):
                chosen_obj = out['chosen']
                break
        if prompt and chosen_obj is not None:
            prompt_to_chosen[prompt] = chosen_obj
    return prompt_to_chosen


def infer_best_conv_index(model_data: List[Dict[str, Any]], gpt_len: int) -> Optional[int]:
    """Infer the most likely conv_index for the given GPT conversation length by
    finding the conv_index with the largest number of helper_index values in [0, gpt_len).
    """
    conv_to_count = defaultdict(int)
    for entry in model_data:
        hi = entry.get('helper_index')
        if isinstance(hi, int) and 0 <= hi < gpt_len:
            conv = entry.get('conv_index')
            if conv is not None:
                conv_to_count[conv] += 1
    if not conv_to_count:
        return None
    # Return conv_index with max count
    return max(conv_to_count.items(), key=lambda kv: kv[1])[0]


def create_comparisons(model_file: str, gpt_file: str, content_file: str, output_file: str, max_samples: int = None, helper_index: Optional[int] = None) -> None:
    # Load inputs
    with open(model_file, 'r') as f:
        model_data = json.load(f)
    with open(gpt_file, 'r') as f:
        gpt_data = json.load(f)

    prompt_to_chosen = load_content_chosen_map(content_file)

    gpt_len = len(gpt_data)
    target_conv = infer_best_conv_index(model_data, gpt_len)

    comparisons = []
    count = 0

    for entry in model_data:
        if max_samples is not None and count >= max_samples:
            break
        if target_conv is not None and entry.get('conv_index') != target_conv:
            continue

        hi = entry.get('helper_index')
        if not isinstance(hi, int) or not (0 <= hi < gpt_len):
            continue
        if helper_index is not None and hi != helper_index:
            continue

        prompt = entry.get('prompt', '')
        if not prompt:
            continue

        chosen = prompt_to_chosen.get(prompt)
        if not chosen:
            continue

        gpt_annotation = gpt_data[hi]

        comparisons.append({
            'prompt': prompt,
            'model_response': chosen,
            'reference_response': gpt_annotation,
            'helper_index': hi,
            'conv_index': entry.get('conv_index')
        })
        count += 1

    with open(output_file, 'w') as f:
        json.dump(comparisons, f, indent=2)

    print(f"Wrote {len(comparisons)} comparisons to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Create prompt comparisons using chosen responses from content.json')
    parser.add_argument('--model-file', required=True, help='Model generations file with prompts and indices')
    parser.add_argument('--gpt-file', required=True, help='GPT annotation file (gpt-5-mini_conv_*)')
    parser.add_argument('--content-file', required=True, help='Path to content.json with chosen/rejected outputs')
    parser.add_argument('--output-file', required=True, help='Output JSON file')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--helper-index', type=int, default=None, help='Select a specific helper index within the matched conversation')

    args = parser.parse_args()

    create_comparisons(
        model_file=args.model_file,
        gpt_file=args.gpt_file,
        content_file=args.content_file,
        output_file=args.output_file,
        max_samples=args.max_samples,
        helper_index=args.helper_index,
    )


if __name__ == '__main__':
    main()
