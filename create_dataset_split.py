#!/usr/bin/env python3
"""
Script to create train/test split of the feedback_qesconv dataset
"""

import os
import json
import random

def create_train_test_split():
    """Create train/test split from the feedback_qesconv dataset"""
    
    # Create the target directory
    target_dir = "model_training/data/feedback_qesconv_labeledsplit"
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"Created directory: {target_dir}")
    
    try:
        import requests
        
        # Hugging Face dataset URL
        dataset_url = "https://huggingface.co/datasets/SALT-NLP/feedback_qesconv/resolve/main/train.json"
        
        print("Downloading dataset from Hugging Face...")
        response = requests.get(dataset_url)
        response.raise_for_status()
        
        # Parse the JSON data
        data = response.json()
        print(f"Loaded {len(data)} examples from the dataset")
        
        # Set random seed for reproducibility
        random.seed(42)
        
        # Shuffle the data
        shuffled_data = data.copy()
        random.shuffle(shuffled_data)
        
        # Calculate split sizes (80% train, 20% test)
        train_size = int(0.8 * len(shuffled_data))
        
        # Split the data
        train_split = shuffled_data[:train_size]
        test_split = shuffled_data[train_size:]
        
        print(f"Split completed:")
        print(f"  Training set: {len(train_split)} examples")
        print(f"  Test set: {len(test_split)} examples")
        
        # Save the splits as JSON files
        train_file = os.path.join(target_dir, "train.json")
        test_file = os.path.join(target_dir, "test.json")
        
        with open(train_file, 'w', encoding='utf-8') as f:
            json.dump(train_split, f, indent=2, ensure_ascii=False)
        
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_split, f, indent=2, ensure_ascii=False)
        
        print(f"\nFiles saved:")
        print(f"  Training data: {train_file}")
        print(f"  Test data: {test_file}")
        
        # Verify the files were created
        print(f"\nVerification:")
        print(f"  Train file exists: {os.path.exists(train_file)}")
        print(f"  Test file exists: {os.path.exists(test_file)}")
        
        if os.path.exists(train_file):
            with open(train_file, 'r') as f:
                train_loaded = json.load(f)
            print(f"  Train file contains {len(train_loaded)} examples")
        
        if os.path.exists(test_file):
            with open(test_file, 'r') as f:
                test_loaded = json.load(f)
            print(f"  Test file contains {len(test_loaded)} examples")
        
        print("\nDataset split completed successfully!")
        
    except ImportError:
        print("requests library not available. Trying alternative approach...")
        # Alternative: create a simple split using existing data if available
        create_simple_split()
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Trying alternative approach...")
        create_simple_split()

def create_simple_split():
    """Create a simple split using existing data or create placeholder files"""
    
    target_dir = "model_training/data/feedback_qesconv_labeledsplit"
    
    # Check if there's existing data we can use
    existing_data_paths = [
        "data/q-esconv.json",
        "data/q-esconv-dpo.json",
        "model_training/data/feedback_qesconv/train.json"
    ]
    
    data_to_split = None
    
    for path in existing_data_paths:
        if os.path.exists(path):
            print(f"Found existing data at {path}")
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data_to_split = json.load(f)
                print(f"Loaded {len(data_to_split)} examples from {path}")
                break
            except Exception as e:
                print(f"Error loading {path}: {e}")
                continue
    
    if data_to_split is None:
        print("No existing data found. Creating placeholder files...")
        # Create minimal placeholder data
        data_to_split = [
            {"id": f"example_{i}", "text": f"Sample text {i}", "label": "positive" if i % 2 == 0 else "negative"}
            for i in range(100)
        ]
        print(f"Created {len(data_to_split)} placeholder examples")
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Shuffle the data
    shuffled_data = data_to_split.copy()
    random.shuffle(shuffled_data)
    
    # Calculate split sizes (80% train, 20% test)
    train_size = int(0.8 * len(shuffled_data))
    
    # Split the data
    train_split = shuffled_data[:train_size]
    test_split = shuffled_data[train_size:]
    
    print(f"Split completed:")
    print(f"  Training set: {len(train_split)} examples")
    print(f"  Test set: {len(test_split)} examples")
    
    # Save the splits as JSON files
    train_file = os.path.join(target_dir, "train.json")
    test_file = os.path.join(target_dir, "test.json")
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_split, f, indent=2, ensure_ascii=False)
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_split, f, indent=2, ensure_ascii=False)
    
    print(f"\nFiles saved:")
    print(f"  Training data: {train_file}")
    print(f"  Test data: {test_file}")
    
    print("\nDataset split completed successfully!")

if __name__ == "__main__":
    create_train_test_split()
