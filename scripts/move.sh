#!/bin/bash

# Create the top-level destination folders
mkdir -p train test validate

# Iterate through every directory (the band names)
for band_dir in */; do
    # Remove trailing slash for the directory name
    band="${band_dir%/}"

    # Skip the newly created destination folders
    if [[ "$band" == "train" || "$band" == "test" || "$band" == "validate" ]]; then
        continue
    fi

    # Move content for each split
    for split in train test validate; do
        if [ -d "$band/$split" ]; then
            # Create band subfolder inside the split folder
            mkdir -p "$split/$band"
            # Move all files from the old location to the new one
            # Using find to handle spaces and ensure we only move files
            find "$band/$split" -maxdepth 1 -type f -exec mv -t "$split/$band/" {} +
            # Remove the now empty split folder inside the band folder
            rmdir "$band/$split"
        fi
    done

    # Optional: remove the band folder if it's now empty
    rmdir "$band" 2>/dev/null
done
