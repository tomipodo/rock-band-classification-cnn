import os
import librosa
import numpy as np
from pathlib import Path

# Configuration
INPUT_DIR = "."  # The directory containing train, test, and validate
OUTPUT_DIR = "./spectrograms" # The target root directory
SR = 44100
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
DURATION = 30 # Enforce exactly 30 seconds for uniform CNN input shapes

def process_file(file_path, out_path):
    # Load audio, automatically resamples to SR and converts to mono
    y, sr = librosa.load(file_path, sr=SR, duration=DURATION)
    
    # Pad array with zeros if the audio chunk is shorter than 30s
    target_length = SR * DURATION
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
        
    # Compute log-mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Save as numpy array (.npy)
    np.save(out_path, log_mel_spec)

def main():
    input_root = Path(INPUT_DIR)
    output_root = Path(OUTPUT_DIR)

    splits = ['train', 'test', 'validate']

    for split in splits:
        split_dir = input_root / split
        if not split_dir.exists():
            continue
            
        for category in split_dir.iterdir():
            if not category.is_dir():
                continue
                
            # Recreate hierarchy in output directory
            out_cat_dir = output_root / split / category.name
            out_cat_dir.mkdir(parents=True, exist_ok=True)
            
            for mp3_file in category.glob('*.mp3'):
                out_file = out_cat_dir / f"{mp3_file.stem}.npy"
                
                # Skip if already processed
                if not out_file.exists():
                    try:
                        process_file(mp3_file, out_file)
                        print(f"Processed: {split}/{category.name}/{mp3_file.name}")
                    except Exception as e:
                        print(f"Error processing {mp3_file}: {e}")

if __name__ == "__main__":
    main()
