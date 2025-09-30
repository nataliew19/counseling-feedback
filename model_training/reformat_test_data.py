#!/usr/bin/env python3
"""
Script to reformat the test data to match the Hugging Face dataset format.

This script takes the current test.json format and converts it to match the format
shown in the Hugging Face dataset viewer:
- conv_index (int64)
- helper_index (int64) 
- text (string)

The script preserves all the data but reorders the fields to match the expected format.
"""

import json
import os
from typing import List, Dict, Any

def reformat_test_data(input_file: str, output_file: str) -> None:
    """
    Reformat test data to match Hugging Face dataset format.
    
    Args:
        input_file: Path to the input test.json file
        output_file: Path to the output reformatted test.json file
    """
    print(f"Reading data from: {input_file}")
    
    # Read the current test data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} entries")
    
    # Reformat each entry to match the Hugging Face format
    reformatted_data = []
    for entry in data:
        # Create new entry with fields in the correct order
        reformatted_entry = {
            "conv_index": entry["conv_index"],
            "helper_index": entry["helper_index"], 
            "text": entry["text"]
        }
        reformatted_data.append(reformatted_entry)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Write the reformatted data
    print(f"Writing reformatted data to: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(reformatted_data, f, indent=2, ensure_ascii=False)
    
    print(f"Successfully reformatted {len(reformatted_data)} entries")
    
    # Print a sample of the reformatted data
    print("\nSample of reformatted data:")
    print(json.dumps(reformatted_data[0], indent=2)[:500] + "...")

def main():
    """Main function to run the reformatting process."""
    # Define paths
    input_file = "/Users/nnataliewang19/Documents/counseling-feedback/model_training/data/feedback_qesconv/test.json"
    output_file = "/Users/nnataliewang19/Documents/counseling-feedback/model_training/data/feedback_qesconv_reformatted/test.json"
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} does not exist!")
        return
    
    # Run the reformatting
    reformat_test_data(input_file, output_file)
    
    print(f"\nReformatting complete!")
    print(f"Original file: {input_file}")
    print(f"Reformatted file: {output_file}")

if __name__ == "__main__":
    main()
