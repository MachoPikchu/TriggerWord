# real_time_mic_detector.py
import pyaudio
import numpy as np
import librosa
import tensorflow as tf
from collections import deque
import threading
import time
import os


class RealTimeTriggerDetector:
    def __init__(self, model_path, sample_rate=22050, chunk_duration=1.0, analysis_duration=5.0):
        """
        Real-time trigger word detector using microphone

        Args:
            model_path: Path to trained model (.h5 file)
            sample_rate: Audio sample rate
            chunk_duration: Duration of each audio chunk in seconds
            analysis_duration: Duration of audio to analyze for trigger detection
        """
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.analysis_duration = analysis_duration
        self.chunk_size = int(sample_rate * chunk_duration)
        self.analysis_samples = int(sample_rate * analysis_duration)

        # Audio buffer to store recent audio
        self.audio_buffer = deque(maxlen=self.analysis_samples)

        # Load the trained model
        print("🔮 Loading trained model...")
        self.model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")

        # PyAudio configuration
        self.audio = pyaudio.PyAudio()
        self.stream = None

        # Detection threshold
        self.detection_threshold = 0.7  # Adjust based on your model's performance
        self.cooldown_time = 2.0  # Seconds between detections
        self.last_detection_time = 0

        # Mel-spectrogram parameters (should match training)
        self.n_mels = 128
        self.hop_length = 512
        self.n_fft = 2048
        self.fmax = 8000

    import tensorflow as tf

    def audio_to_melspectrogram_tf(self,audio):
        audio = tf.convert_to_tensor(audio, dtype=tf.float32)

        # Compute STFT
        stft = tf.signal.stft(audio, frame_length=1024, frame_step=512)
        spectrogram = tf.abs(stft)

        # Compute mel filterbank
        num_spectrogram_bins = spectrogram.shape[-1]
        linear_to_mel_weight_matrix = tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=self.n_mels,
            num_spectrogram_bins=num_spectrogram_bins,
            sample_rate=self.sample_rate,
            upper_edge_hertz=self.fmax
        )
        mel_spectrogram = tf.matmul(tf.square(spectrogram), linear_to_mel_weight_matrix)

        # Convert to log scale and normalize
        log_mel = tf.math.log(mel_spectrogram + 1e-6)
        log_mel = (log_mel - tf.reduce_min(log_mel)) / (tf.reduce_max(log_mel) - tf.reduce_min(log_mel))
        return log_mel.numpy()

    def audio_to_melspectrogram(self, audio):
        """Convert audio to mel-spectrogram (same as training)"""
        try:
            # Ensure audio is the correct length
            if len(audio) < self.analysis_samples:
                audio = np.pad(audio, (0, self.analysis_samples - len(audio)), mode='constant')
            elif len(audio) > self.analysis_samples:
                audio = audio[:self.analysis_samples]

            # Create mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=self.n_mels,
                hop_length=self.hop_length,
                n_fft=self.n_fft,
                fmax=self.fmax
            )

            # Convert to dB scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            # Normalize to [0, 1] (same as training)
            mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min())

            return mel_spec_db

        except Exception as e:
            print(f"Error creating mel-spectrogram: {e}")
            return None

    def process_audio_chunk(self, audio_chunk):
        """Process incoming audio chunk and check for trigger word"""
        # Add new audio to buffer
        self.audio_buffer.extend(audio_chunk)

        # Only process if we have enough audio for analysis
        if len(self.audio_buffer) >= self.analysis_samples:
            # Get the most recent analysis_duration of audio
            analysis_audio = np.array(list(self.audio_buffer))[-self.analysis_samples:]

            # Convert to mel-spectrogram
            mel_spec = self.audio_to_melspectrogram_tf(analysis_audio)

            if mel_spec is not None:
                # Prepare for model prediction
                mel_spec = mel_spec[np.newaxis, ..., np.newaxis]  # Add batch and channel dimensions

                # Predict
                prediction = self.model.predict(mel_spec, verbose=0)
                trigger_probability = prediction[0][0]

                # Check cooldown period
                current_time = time.time()
                time_since_last_detection = current_time - self.last_detection_time

                # Check if trigger word detected
                if (trigger_probability > self.detection_threshold and
                        time_since_last_detection > self.cooldown_time):
                    self.last_detection_time = current_time
                    return True, trigger_probability

                return False, trigger_probability

        return False, 0.0

    def audio_callback(self, in_data, frame_count, time_info, status):
        """Callback function for audio stream"""
        if status:
            print(f"Audio stream status: {status}")

        # Convert bytes to numpy array
        audio_chunk = np.frombuffer(in_data, dtype=np.float32)

        # Process audio for trigger detection
        detected, probability = self.process_audio_chunk(audio_chunk)

        if detected:
            print(f"🚨 TRIGGER WORD DETECTED! (Probability: {probability:.3f})")
        else:
            # Show probability in real-time (optional)
            if probability > 0.1:  # Only show if there's some activity
                print(f"Listening... [Probability: {probability:.3f}]", end='\r')

        return (in_data, pyaudio.paContinue)

    def start_listening(self):
        """Start listening for trigger words"""
        print("🎤 Starting real-time trigger word detection...")
        print("   Press Ctrl+C to stop")
        print(f"   Detection threshold: {self.detection_threshold}")
        print(f"   Analysis window: {self.analysis_duration}s")
        print("-" * 50)

        try:
            # Open audio stream
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self.audio_callback
            )

            print("✅ Microphone activated - Listening for trigger word...")

            # Keep the stream active
            self.stream.start_stream()
            while self.stream.is_active():
                time.sleep(0.1)

        except KeyboardInterrupt:
            print("\n⏹️  Stopping detection...")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            self.stop_listening()

    def stop_listening(self):
        """Stop listening and clean up"""
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.audio.terminate()
        print("✅ Microphone released")


def test_microphone():
    """Test if microphone is working"""
    audio = pyaudio.PyAudio()

    # Check available devices
    print("🔍 Checking audio devices...")
    for i in range(audio.get_device_count()):
        device_info = audio.get_device_info_by_index(i)
        if device_info['maxInputChannels'] > 0:
            print(f"   Device {i}: {device_info['name']}")

    # Test default device
    try:
        stream = audio.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=22050,
            input=True,
            frames_per_buffer=1024
        )
        stream.stop_stream()
        stream.close()
        print("✅ Microphone test passed!")
        return True
    except Exception as e:
        print(f"❌ Microphone test failed: {e}")
        return False
    finally:
        audio.terminate()


def main():
    # Configuration
    MODEL_PATH = "models/trigger_detector_raw.h5"  # Change to your model path

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        print("Please make sure you have trained the model first.")
        return

    # Test microphone first
    print("🔊 Audio System Check")
    print("-" * 30)
    if not test_microphone():
        print("Please check your microphone settings and try again.")
        return

    print("\n🎯 Trigger Word Detection Setup")
    print("-" * 30)

    # Create detector
    detector = RealTimeTriggerDetector(
        model_path=MODEL_PATH,
        sample_rate=22050,
        chunk_duration=1.0,  # Process 1-second chunks
        analysis_duration=5.0  # Analyze last 5 seconds
    )

    # Adjust threshold if needed
    response = input(f"Detection threshold is {detector.detection_threshold}. Change? (y/n): ")
    if response.lower() == 'y':
        try:
            new_threshold = float(input("Enter new threshold (0.1-0.9): "))
            if 0.1 <= new_threshold <= 0.9:
                detector.detection_threshold = new_threshold
                print(f"✅ Threshold set to {new_threshold}")
            else:
                print("❌ Invalid threshold. Using default.")
        except ValueError:
            print("❌ Invalid input. Using default threshold.")

    # Start detection
    print("\n" + "=" * 50)
    detector.start_listening()


if __name__ == "__main__":
    main()