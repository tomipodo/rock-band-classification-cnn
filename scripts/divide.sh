#!/bin/bash

# Create directories
mkdir -p train test validate

# 1. Generate a shuffled list of files, handling spaces safely
# We use a temporary file to store the shuffled list to avoid array splitting issues
find . -maxdepth 1 -type f -name "*.mp3" | shuf > shuffled_list.txt

# 2. Move files based on counts using 'read' to handle lines/spaces
i=1
while IFS= read -r file; do
    if [ $i -le 156 ]; then
        mv "$file" ./train/
    elif [ $i -le 204 ]; then # 156 + 48
        mv "$file" ./test/
    elif [ $i -le 224 ]; then # 204 + 20
        mv "$file" ./validate/
    else
        break
    fi
    ((i++))
done < shuffled_list.txt

# Clean up
rm shuffled_list.txt
