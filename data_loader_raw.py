# data_loader_raw.py
import numpy as np
import librosa
import os
from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split


class RawDataLoader:
    def __init__(self, config):
        self.config = config

    def load_and_process_audio(self, audio_path, target_duration=None):
        """Load raw audio and process it for training"""
        try:
            # Load audio with original sample rate
            y, sr = librosa.load(audio_path, sr=None)
            original_duration = len(y) / sr

            # Resample to target sample rate if needed
            if sr != self.config.SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=sr, target_sr=self.config.SAMPLE_RATE)
                sr = self.config.SAMPLE_RATE

            # If target_duration is specified, pad/truncate
            if target_duration:
                target_samples = int(target_duration * sr)
                if len(y) < target_samples:
                    # Pad with silence
                    padding = target_samples - len(y)
                    y = np.pad(y, (0, padding), mode='constant')
                elif len(y) > target_samples:
                    # Truncate to target duration
                    y = y[:target_samples]

            return y, sr, original_duration

        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return None, None, 0

    def audio_to_melspectrogram(self, audio, sr):
        """Convert audio to mel-spectrogram"""
        try:
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_mels=self.config.N_MELS,
                hop_length=self.config.HOP_LENGTH,
                n_fft=self.config.N_FFT,
                fmax=self.config.FMAX
            )

            # Convert to dB scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            # Normalize to [0, 1]
            mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min())

            return mel_spec_db

        except Exception as e:
            print(f"Error creating mel-spectrogram: {e}")
            return None

    def analyze_raw_data(self):
        """Analyze the raw data to understand what we're working with"""
        print("🔍 Analyzing raw data...")

        data_info = {
            'trigger': {'files': [], 'durations': []},
            'non_trigger': {'files': [], 'durations': []}
        }

        # Analyze trigger data
        if os.path.exists(self.config.TRIGGER_DATA_PATH):
            trigger_files = list(Path(self.config.TRIGGER_DATA_PATH).glob("*.wav"))
            for audio_file in trigger_files:
                y, sr, duration = self.load_and_process_audio(audio_file)
                if y is not None:
                    data_info['trigger']['files'].append(audio_file)
                    data_info['trigger']['durations'].append(duration)

        # Analyze non-trigger data
        if os.path.exists(self.config.NON_TRIGGER_DATA_PATH):
            non_trigger_files = list(Path(self.config.NON_TRIGGER_DATA_PATH).glob("*.wav"))
            for audio_file in non_trigger_files:
                y, sr, duration = self.load_and_process_audio(audio_file)
                if y is not None:
                    data_info['non_trigger']['files'].append(audio_file)
                    data_info['non_trigger']['durations'].append(duration)

        # Print analysis
        print(f"\n📊 RAW DATA ANALYSIS:")
        for label, info in data_info.items():
            if info['files']:
                durations = info['durations']
                print(f"   {label.upper()}:")
                print(f"     Files: {len(info['files'])}")
                print(
                    f"     Duration - Min: {min(durations):.2f}s, Max: {max(durations):.2f}s, Avg: {np.mean(durations):.2f}s")
            else:
                print(f"   {label.upper()}: No files found!")

        return data_info

    def create_dataset_from_raw(self, strategy='dynamic'):
        """
        Create dataset from raw audio files

        Strategies:
        - 'dynamic': Keep original lengths, use variable input size
        - 'fixed': Pad/truncate to fixed duration
        - 'split': Split long files into segments
        """
        X = []
        y = []
        file_info = []

        print(f"🎵 Creating dataset using '{strategy}' strategy...")

        # Load trigger files
        trigger_files = list(Path(self.config.TRIGGER_DATA_PATH).glob("*.wav"))
        print(f"   Loading {len(trigger_files)} trigger files...")

        for audio_file in trigger_files:
            if strategy == 'fixed':
                audio, sr, _ = self.load_and_process_audio(audio_file, target_duration=self.config.DURATION)
            else:
                audio, sr, orig_duration = self.load_and_process_audio(audio_file)

            if audio is not None:
                mel_spec = self.audio_to_melspectrogram(audio, sr)
                if mel_spec is not None:
                    X.append(mel_spec)
                    y.append(1)  # Trigger class
                    file_info.append({
                        'file': str(audio_file),
                        'original_duration': len(audio) / sr,
                        'shape': mel_spec.shape
                    })

        # Load non-trigger files
        non_trigger_files = list(Path(self.config.NON_TRIGGER_DATA_PATH).glob("*.wav"))
        print(f"   Loading {len(non_trigger_files)} non-trigger files...")

        for audio_file in non_trigger_files:
            if strategy == 'fixed':
                audio, sr, _ = self.load_and_process_audio(audio_file, target_duration=self.config.DURATION)
            else:
                audio, sr, orig_duration = self.load_and_process_audio(audio_file)

            if audio is not None:
                mel_spec = self.audio_to_melspectrogram(audio, sr)
                if mel_spec is not None:
                    X.append(mel_spec)
                    y.append(0)  # Non-trigger class
                    file_info.append({
                        'file': str(audio_file),
                        'original_duration': len(audio) / sr,
                        'shape': mel_spec.shape
                    })

        if not X:
            raise ValueError("❌ No valid audio files found!")

        print(f"✅ Dataset created: {len(X)} samples")
        print(f"   Trigger: {sum(y)}, Non-trigger: {len(y) - sum(y)}")

        return X, y, file_info

    def prepare_dynamic_dataset(self, X, y):
        """Prepare dataset with variable-length spectrograms"""
        # Find maximum dimensions for padding
        max_height = max([x.shape[0] for x in X])
        max_width = max([x.shape[1] for x in X])

        print(f"📏 Spectrogram dimensions - Max: {max_height}x{max_width}")

        # Pad spectrograms to maximum size
        X_padded = []
        for x in X:
            pad_height = max_height - x.shape[0]
            pad_width = max_width - x.shape[1]

            # Only pad if needed
            if pad_height > 0 or pad_width > 0:
                x_padded = np.pad(x, ((0, pad_height), (0, pad_width)), mode='constant')
                X_padded.append(x_padded)
            else:
                X_padded.append(x)

        X_array = np.array(X_padded)
        y_array = np.array(y)

        # Add channel dimension
        X_array = X_array[..., np.newaxis]

        print(f"📦 Final dataset shape: {X_array.shape}")

        return X_array, y_array, (max_height, max_width)