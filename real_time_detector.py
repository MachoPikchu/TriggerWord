# real_time_debug.py
import pyaudio
import numpy as np
import librosa
import tensorflow as tf
from collections import deque
import time
import os


class DebugTriggerDetector:
    def __init__(self, model_path="models/best_model.h5"):
        print("🔮 Loading model...")
        self.model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded!")

        # Audio parameters (MUST match training)
        self.sample_rate = 22050
        self.chunk_size = 1024  # Smaller chunks for faster response
        self.buffer_duration = 5.0  # 5-second analysis window
        self.buffer_size = int(self.sample_rate * self.buffer_duration)

        # Audio buffer
        self.audio_buffer = deque(maxlen=self.buffer_size)

        # PyAudio
        self.audio = pyaudio.PyAudio()
        self.stream = None

        # Detection settings
        self.threshold = 0.55  # Start with lower threshold
        self.last_detection = 0
        self.cooldown = 2.0  # Seconds between detections

        # Debug counters
        self.processing_count = 0

        print(f"📊 Buffer: {self.buffer_size} samples ({self.buffer_duration}s)")
        print(f"🎯 Threshold: {self.threshold}")

    def audio_to_melspectrogram(self, audio):
        """Convert audio to mel-spectrogram (EXACTLY like training)"""
        try:
            # Ensure we have exactly 5 seconds of audio
            if len(audio) < self.buffer_size:
                # Pad with zeros (silence)
                audio = np.pad(audio, (0, self.buffer_size - len(audio)), mode='constant')
            elif len(audio) > self.buffer_size:
                audio = audio[:self.buffer_size]

            # Create mel-spectrogram (SAME parameters as training)
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=128,
                hop_length=512,
                n_fft=2048,
                fmax=8000
            )

            # Convert to dB
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            # Normalize to [0, 1]
            if mel_spec_db.max() - mel_spec_db.min() > 0:
                mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min())
            else:
                mel_spec_db = np.zeros_like(mel_spec_db)

            return mel_spec_db

        except Exception as e:
            print(f"❌ Mel-spectrogram error: {e}")
            return None

    def process_audio(self):
        """Process current audio buffer and check for trigger"""
        if len(self.audio_buffer) < self.buffer_size:
            return 0.0

        # Convert buffer to numpy array
        audio_data = np.array(self.audio_buffer)

        # Create mel-spectrogram
        mel_spec = self.audio_to_melspectrogram(audio_data)
        if mel_spec is None:
            return 0.0

        # Prepare for model (add batch and channel dimensions)
        mel_spec_ready = mel_spec[np.newaxis, ..., np.newaxis]

        # Predict
        try:
            prediction = self.model.predict(mel_spec_ready, verbose=0)
            probability = float(prediction[0][0])

            self.processing_count += 1
            if self.processing_count % 10 == 0:  # Print every 10 processing cycles
                print(f"📊 Processing... [Prob: {probability:.3f}, Buffer: {len(self.audio_buffer)}]")

            return probability

        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return 0.0

    def start_detection(self):
        """Start real-time detection"""
        print("\n🎤 Starting real-time detection...")
        print("   Speak your trigger word clearly")
        print("   Press Ctrl+C to stop\n")

        def audio_callback(in_data, frame_count, time_info, status):
            # Convert bytes to numpy array
            audio_chunk = np.frombuffer(in_data, dtype=np.float32)

            # Add to buffer
            self.audio_buffer.extend(audio_chunk)

            # Process audio if buffer is full
            probability = self.process_audio()

            # Check for detection
            current_time = time.time()
            if (probability > self.threshold and
                    current_time - self.last_detection > self.cooldown):
                self.last_detection = current_time
                print(f"🚨🚨🚨 TRIGGER DETECTED! Confidence: {probability:.3f} 🚨🚨🚨")

            return (in_data, pyaudio.paContinue)

        try:
            # Open stream
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=audio_callback,
                input_device_index=None  # Use default device
            )

            print("✅ Microphone active - Listening...")
            self.stream.start_stream()

            # Keep running
            while self.stream.is_active():
                time.sleep(0.1)

        except KeyboardInterrupt:
            print("\n🛑 Stopping...")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            self.stop()

    def stop(self):
        """Cleanup"""
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.audio.terminate()
        print("✅ Cleanup complete")


def test_audio_system():
    """Test audio system before starting"""
    print("🔊 Testing audio system...")

    audio = pyaudio.PyAudio()

    # List devices
    print("Available input devices:")
    for i in range(audio.get_device_count()):
        dev = audio.get_device_info_by_index(i)
        if dev['maxInputChannels'] > 0:
            print(f"  {i}: {dev['name']}")

    # Test recording
    try:
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=22050,
            input=True,
            frames_per_buffer=1024
        )

        # Read a chunk to test
        data = stream.read(1024, exception_on_overflow=False)
        print("✅ Microphone test passed!")

        stream.stop_stream()
        stream.close()
        return True

    except Exception as e:
        print(f"❌ Microphone test failed: {e}")
        return False
    finally:
        audio.terminate()


def main():
    # Check model exists
    model_path = "models/best_model.h5"
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please train your model first!")
        return

    # Test audio
    if not test_audio_system():
        return

    # Create detector
    detector = DebugTriggerDetector(model_path)

    # Adjust settings
    print("\n⚙️  Configuration:")
    try:
        new_thresh = input(f"Detection threshold (current: {detector.threshold}): ")
        if new_thresh:
            detector.threshold = float(new_thresh)
    except:
        pass

    # Start detection
    print("\n" + "=" * 50)
    detector.start_detection()


if __name__ == "__main__":
    main()