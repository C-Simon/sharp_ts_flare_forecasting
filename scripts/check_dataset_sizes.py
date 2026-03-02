#!/usr/bin/env python3
"""
Check the actual sizes of the test datasets
"""

import h5py
import numpy as np

def check_dataset_size(h5_path, dataset_name):
    """Check the size of a dataset in an HDF5 file."""
    try:
        with h5py.File(h5_path, 'r') as f:
            if dataset_name in f:
                data = f[dataset_name][:]
                return len(data)
            else:
                print(f"Dataset '{dataset_name}' not found in {h5_path}")
                print(f"Available datasets: {list(f.keys())}")
                return None
    except Exception as e:
        print(f"Error reading {h5_path}: {e}")
        return None

def main():
    print("Checking dataset sizes...")
    
    # Clean dataset test file
    clean_test_path = "data/dataset_splits/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/splits/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct_test.h5"
    
    # Full dataset test file
    full_test_path = "data/dataset_splits/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/splits/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct_test.h5"
    
    print("\n=== CLEAN DATASET TEST ===")
    clean_size = check_dataset_size(clean_test_path, 'Y')
    if clean_size is not None:
        print(f"Clean test set samples: {clean_size}")
    
    print("\n=== FULL DATASET TEST ===")
    full_size = check_dataset_size(full_test_path, 'Y')
    if full_size is not None:
        print(f"Full test set samples: {full_size}")
    
    print("\n=== SUMMARY ===")
    if clean_size is not None and full_size is not None:
        print(f"Clean test set: {clean_size} samples")
        print(f"Full test set: {full_size} samples")
        print(f"Difference: {full_size - clean_size} samples")
        print(f"Clean-Only subset (overlap): {clean_size} samples")
        print(f"Full-Only subset (non-overlap): {full_size - clean_size} samples")

if __name__ == "__main__":
    main()
