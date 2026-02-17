import numpy as np
import os
import h5py
from pathlib import Path

# Configuration parameters
OUTPUT_BASE_PATH = "./data/Darcy-merged/merge_{}.npy"
INPUT_DATA_DIR = "./lowresdata"

# Image parameters
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32
NUM_CHANNELS = 2
PRINT_INTERVAL = 500

# Create the output directory if it doesn't exist
os.makedirs(os.path.dirname(OUTPUT_BASE_PATH), exist_ok=True)

# Find all .h5 files in input directory
h5_files = sorted(Path(INPUT_DATA_DIR).glob('*.h5'))

if not h5_files:
    print(f"No .h5 files found in {INPUT_DATA_DIR}")
    exit(1)

print(f"Found {len(h5_files)} HDF5 file(s) to process\n")

global_sample_idx = 0

# Process each HDF5 file
for file_idx, h5_path in enumerate(h5_files, 1):
    print(f"Processing file {file_idx}/{len(h5_files)}: {h5_path.name}")
    
    try:
        with h5py.File(h5_path, "r") as f:
            # Support multiple key naming conventions
            if 'thresh_a_data' in f and 'thresh_p_data' in f:
                a = f["thresh_a_data"][:]
                u = f["thresh_p_data"][:]
            elif 'a' in f and 'u' in f:
                a = f["a"][:]
                u = f["u"][:]
            else:
                print(f"  Warning: Unknown keys {list(f.keys())}, skipping file")
                continue
            
            n_samples = a.shape[0]
            print(f"  Samples in this file: {n_samples}")

            # Process each sample in the file
            for i in range(n_samples):
                f1 = a[i]
                f2 = u[i]

                # Normalize to [-1, 1] range for diffusion model
                # Clip to ensure values are within expected ranges
                f1_normalized = np.clip(f1, -1.5, 1.5) / 1.5   # [-1.5, 1.5] -> [-1, 1]
                f2_normalized = np.clip(f2, -1.0, 1.0)          # [-1, 1] (already normalized)

                # Combine into 2-channel image [H, W, 2]
                combined = np.stack((f1_normalized, f2_normalized), axis=-1).astype(np.float32)

                # Save to NPY file
                output_file_path = OUTPUT_BASE_PATH.format(global_sample_idx)
                np.save(output_file_path, combined)

                assert combined.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CHANNELS), \
                    f"Shape mismatch: expected {(IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CHANNELS)}, got {combined.shape}"
                
                if i % PRINT_INTERVAL == 0:
                    print(f"  Saved sample {i} (global index {global_sample_idx})")
                    print(f"    Min: {combined.min():.4f}, Max: {combined.max():.4f}")
                
                global_sample_idx += 1
    
    except Exception as e:
        print(f"  Error processing {h5_path.name}: {e}")
        continue

print(f"\n✓ Finished processing!")
print(f"  Total samples processed: {global_sample_idx}")
print(f"  Output directory: {os.path.dirname(OUTPUT_BASE_PATH)}/")
