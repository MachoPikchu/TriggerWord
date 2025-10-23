import librosa
import soundfile as sf
import os
import math


def super_simple_split():
    """Super simple WAV file splitter - 5 second segments"""

    input_file = "white_noise.wav"  # CHANGE THIS
    output_dir = "split_files"
    segment_duration = 5  # 5 seconds

    print(f"Splitting: {input_file}")

    # Check if file exists
    if not os.path.exists(input_file):
        print(f"File not found: {input_file}")
        return

    # Load audio
    y, sr = librosa.load(input_file, sr=22050)
    total_duration = len(y) / sr

    print(f"Audio duration: {total_duration:.2f} seconds")

    # Calculate segments
    segment_samples = segment_duration * sr
    num_segments = math.ceil(len(y) / segment_samples)

    print(f"Creating {num_segments} segments of {segment_duration} seconds each")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(input_file))[0]

    # Split and save
    for i in range(num_segments):
        start = i * segment_samples
        end = start + segment_samples

        # Handle last segment
        if end > len(y):
            end = len(y)

        segment = y[start:end]

        # Only save segments that are at least 1 second
        if len(segment) >= sr:
            output_file = f"{output_dir}/{base_name}_part_{i + 1:03d}.wav"
            sf.write(output_file, segment, sr)
            print(f"Saved: {output_file}")

    print(f"✅ Done! Created segments in '{output_dir}'")


# Run it!
super_simple_split()