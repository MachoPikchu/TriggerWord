import librosa
import numpy as np
import soundfile as sf
import os
import argparse
from pathlib import Path
import random


class AudioAugmentor:
    def __init__(self, target_sr=22050):
        self.target_sr = target_sr

    def load_audio(self, audio_path):
        """Load audio file"""
        try:
            # Clean the file path
            audio_path = str(audio_path).strip().strip('"').strip("'")
            print(f"Loading audio: {audio_path}")

            if not os.path.exists(audio_path):
                print(f"File does not exist: {audio_path}")
                return None, None

            y, sr = librosa.load(audio_path, sr=self.target_sr)
            print(f"Successfully loaded audio: {len(y)} samples, {sr} Hz")
            return y, sr
        except Exception as e:
            print(f"Error loading audio {audio_path}: {e}")
            return None, None

    def save_audio(self, audio, output_path, sr):
        """Save audio to file"""
        try:
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            sf.write(output_path, audio, sr)
            print(f"Saved: {output_path}")
            return True
        except Exception as e:
            print(f"Error saving audio {output_path}: {e}")
            return False

    def add_noise(self, audio, noise_level=0.005):
        """Add random noise to audio"""
        noise = np.random.normal(0, noise_level, audio.shape)
        return audio + noise

    def time_stretch(self, audio, rate=1.2):
        """Time stretching without changing pitch"""
        return librosa.effects.time_stretch(audio, rate=rate)

    def pitch_shift(self, audio, sr, n_steps=2):
        """Pitch shifting"""
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

    def change_volume(self, audio, db_change=3):
        """Change volume in dB"""
        return audio * (10 ** (db_change / 20))

    def reverse_audio(self, audio):
        """Reverse the audio (play backwards)"""
        return audio[::-1]

    def time_shift(self, audio, shift_max=0.2):
        """Time shifting (roll the array)"""
        shift = np.random.randint(int(len(audio) * shift_max))
        return np.roll(audio, shift)

    def low_pass_filter(self, audio, sr, cutoff=3000):
        """Simple low-pass filter"""
        from scipy import signal
        nyquist = sr / 2
        normal_cutoff = cutoff / nyquist
        b, a = signal.butter(4, normal_cutoff, btype='low', analog=False)
        return signal.filtfilt(b, a, audio)

    def high_pass_filter(self, audio, sr, cutoff=200):
        """Simple high-pass filter"""
        from scipy import signal
        nyquist = sr / 2
        normal_cutoff = cutoff / nyquist
        b, a = signal.butter(4, normal_cutoff, btype='high', analog=False)
        return signal.filtfilt(b, a, audio)

    def clip_audio(self, audio, threshold=0.1):
        """Add clipping distortion"""
        return np.clip(audio, -threshold, threshold)

    def augment_audio(self, audio, sr, augmentations=10):
        """Generate multiple augmented versions of audio"""
        augmented_audios = []

        # Original audio (first version)
        augmented_audios.append(('original', audio))

        # Generate augmentations
        for i in range(1, augmentations):
            aug_audio = audio.copy()
            aug_type = []

            # Apply random combinations of augmentations
            # Include backwards audio as one of the possible augmentations
            if random.random() > 0.8:  # 20% chance to reverse audio
                aug_audio = self.reverse_audio(aug_audio)
                aug_type.append('backwards')

            if random.random() > 0.3:
                aug_audio = self.add_noise(aug_audio, noise_level=random.uniform(0.001, 0.01))
                aug_type.append('noise')

            if random.random() > 0.5:
                stretch_rate = random.uniform(0.8, 1.2)
                aug_audio = self.time_stretch(aug_audio, rate=stretch_rate)
                aug_type.append(f'stretch_{stretch_rate:.1f}')

            if random.random() > 0.5:
                pitch_steps = random.choice([-2, -1, 1, 2])
                aug_audio = self.pitch_shift(aug_audio, sr, n_steps=pitch_steps)
                aug_type.append(f'pitch_{pitch_steps}')

            if random.random() > 0.6:
                volume_change = random.uniform(-6, 6)
                aug_audio = self.change_volume(aug_audio, db_change=volume_change)
                aug_type.append(f'vol_{volume_change:.1f}db')

            if random.random() > 0.7 and 'backwards' not in aug_type:
                shift_factor = random.uniform(0.1, 0.3)
                aug_audio = self.time_shift(aug_audio, shift_max=shift_factor)
                aug_type.append(f'timeshift_{shift_factor:.2f}')

            if random.random() > 0.8:
                if random.random() > 0.5:
                    aug_audio = self.low_pass_filter(aug_audio, sr, cutoff=random.uniform(2000, 4000))
                    aug_type.append('lowpass')
                else:
                    aug_audio = self.high_pass_filter(aug_audio, sr, cutoff=random.uniform(300, 800))
                    aug_type.append('highpass')

            # Ensure the augmented audio has the same length as original
            if len(aug_audio) > len(audio):
                aug_audio = aug_audio[:len(audio)]
            elif len(aug_audio) < len(audio):
                aug_audio = np.pad(aug_audio, (0, len(audio) - len(aug_audio)), mode='constant')

            augmented_audios.append(('_'.join(aug_type), aug_audio))

        return augmented_audios

    def create_backwards_variants(self, audio, sr, num_variants=3):
        """Create multiple backwards audio variants with different combinations"""
        backwards_variants = []

        # Pure backwards audio
        pure_backwards = self.reverse_audio(audio)
        backwards_variants.append(('backwards_pure', pure_backwards))

        # Backwards with other augmentations
        for i in range(1, num_variants):
            aug_audio = self.reverse_audio(audio)
            aug_type = ['backwards']

            # Add other augmentations to backwards audio
            if random.random() > 0.5:
                aug_audio = self.add_noise(aug_audio, noise_level=random.uniform(0.001, 0.008))
                aug_type.append('noise')

            if random.random() > 0.5:
                stretch_rate = random.uniform(0.9, 1.1)
                aug_audio = self.time_stretch(aug_audio, rate=stretch_rate)
                aug_type.append(f'stretch_{stretch_rate:.1f}')

            if random.random() > 0.5:
                volume_change = random.uniform(-3, 3)
                aug_audio = self.change_volume(aug_audio, db_change=volume_change)
                aug_type.append(f'vol_{volume_change:.1f}db')

            backwards_variants.append(('_'.join(aug_type), aug_audio))

        return backwards_variants


def augment_single_file(input_path, output_dir, augmentations=10, include_backwards=True):
    """Augment a single audio file"""
    augmentor = AudioAugmentor()

    # Clean paths
    input_path = str(input_path).strip().strip('"').strip("'")
    output_dir = str(output_dir).strip().strip('"').strip("'")

    print(f"Input path: {input_path}")
    print(f"Output directory: {output_dir}")

    # Load audio
    audio, sr = augmentor.load_audio(input_path)
    if audio is None:
        print("Failed to load audio file")
        return False

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Generate augmentations
    if include_backwards:
        # Include specific backwards variants
        augmented_versions = augmentor.augment_audio(audio, sr, augmentations)

        # Add extra backwards variants if we have room
        if augmentations > 5:
            backwards_variants = augmentor.create_backwards_variants(audio, sr, num_variants=2)
            # Replace some regular augmentations with backwards variants
            for i, (name, variant) in enumerate(backwards_variants):
                if i + 1 < len(augmented_versions):
                    augmented_versions[i + 1] = (name, variant)
    else:
        augmented_versions = augmentor.augment_audio(audio, sr, augmentations)

    # Save all versions
    base_name = Path(input_path).stem
    saved_files = []

    for i, (aug_type, aug_audio) in enumerate(augmented_versions):
        if i == 0:
            output_filename = f"{base_name}_original.wav"
        else:
            output_filename = f"{base_name}_aug_{i:02d}_{aug_type}.wav"

        output_path = os.path.join(output_dir, output_filename)
        if augmentor.save_audio(aug_audio, output_path, sr):
            saved_files.append(output_path)

    print(f"Created {len(saved_files)} augmented files for {input_path}")
    return saved_files


def create_specific_backwards_file(input_path, output_dir):
    """Create a specific backwards audio file"""
    augmentor = AudioAugmentor()

    # Load audio
    audio, sr = augmentor.load_audio(input_path)
    if audio is None:
        return False

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create backwards audio
    backwards_audio = augmentor.reverse_audio(audio)

    # Save backwards file
    base_name = Path(input_path).stem
    output_path = os.path.join(output_dir, f"{base_name}_backwards.wav")

    if augmentor.save_audio(backwards_audio, output_path, sr):
        print(f"Created backwards audio: {output_path}")
        return True
    return False


# SIMPLE USAGE FUNCTION
def simple_augment():
    """Simple function to run augmentation without command line arguments"""

    input_file = "test_recording_005.wav"
    output_directory = "augmented_output"

    print("Starting audio augmentation...")
    print(f"Input file: {input_file}")
    print(f"Output directory: {output_directory}")

    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"ERROR: File '{input_file}' not found!")
        print("Please make sure the file exists in the current directory.")
        print("Current directory files:")
        for file in os.listdir('.'):
            if file.endswith('.wav'):
                print(f"  - {file}")
        return

    # Run augmentation with backwards audio included
    success = augment_single_file(input_file, output_directory, augmentations=10, include_backwards=True)

    if success:
        print("✅ Augmentation completed successfully!")
        print(f"Check the '{output_directory}' folder for your 10 augmented files.")
        print("Includes backwards audio variants!")
    else:
        print("❌ Augmentation failed!")


def quick_backwards_demo():
    """Quick demo to create backwards audio"""
    input_file = "test_1.wav"
    output_directory = "backwards_demo"

    if not os.path.exists(input_file):
        print(f"File '{input_file}' not found!")
        return

    print("Creating backwards audio demo...")
    create_specific_backwards_file(input_file, output_directory)

    # Also create a few augmented versions with backwards
    augment_single_file(input_file, output_directory, augmentations=5, include_backwards=True)


if __name__ == "__main__":
    # CHOOSE ONE METHOD:

    # METHOD 1: Full augmentation with backwards audio
    simple_augment()

    # METHOD 2: Quick backwards audio demo only
    # quick_backwards_demo()