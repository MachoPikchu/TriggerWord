import pyaudio
import wave
import threading
import time
import os
from datetime import datetime


class AudioRecorder:
    def __init__(self, channels=1, rate=44100, chunk=1024, format=pyaudio.paInt16):
        """
        Initialize audio recorder

        Parameters:
        - channels: Number of audio channels (1=mono, 2=stereo)
        - rate: Sample rate (Hz)
        - chunk: Buffer size
        - format: Audio format
        """
        self.channels = channels
        self.rate = rate
        self.chunk = chunk
        self.format = format
        self.frames = []
        self.is_recording = False
        self.audio = pyaudio.PyAudio()

    def start_recording(self, filename=None, duration=None):
        """
        Start recording audio

        Parameters:
        - filename: Output WAV file name
        - duration: Recording duration in seconds (optional)
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"recording_{timestamp}.wav"

        self.filename = filename
        self.frames = []
        self.is_recording = True

        # Open stream
        self.stream = self.audio.open(
            format=self.format,
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk
        )

        print(f"Recording started... (Press Ctrl+C to stop)")
        if duration:
            print(f"Recording for {duration} seconds")

        # Start recording thread
        self.recording_thread = threading.Thread(
            target=self._record_audio,
            args=(duration,)
        )
        self.recording_thread.start()

    def _record_audio(self, duration=None):
        """Internal method to record audio"""
        start_time = time.time()

        try:
            while self.is_recording:
                if duration and (time.time() - start_time) >= duration:
                    break

                data = self.stream.read(self.chunk, exception_on_overflow=False)
                self.frames.append(data)

        except KeyboardInterrupt:
            pass
        finally:
            self.stop_recording()

    def stop_recording(self):
        """Stop recording and save to file"""
        if hasattr(self, 'stream') and self.stream:
            self.is_recording = False
            self.stream.stop_stream()
            self.stream.close()

            # Save to WAV file
            self._save_to_wav()
            print(f"Recording saved as: {self.filename}")

    def _save_to_wav(self):
        """Save recorded frames to WAV file"""
        wf = wave.open(self.filename, 'wb')
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.audio.get_sample_size(self.format))
        wf.setframerate(self.rate)
        wf.writeframes(b''.join(self.frames))
        wf.close()

    def close(self):
        """Clean up resources"""
        if hasattr(self, 'audio'):
            self.audio.terminate()


def simple_record(duration=5, filename=None):
    """
    Simple one-shot recording function

    Parameters:
    - duration: Recording duration in seconds
    - filename: Output filename
    """
    recorder = AudioRecorder()

    try:
        print(f"Recording for {duration} seconds...")
        recorder.start_recording(filename=filename, duration=duration)

        # Wait for recording to complete
        while recorder.is_recording:
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nRecording interrupted by user")
        recorder.stop_recording()
    finally:
        recorder.close()


# Interactive recording script
def interactive_recorder():
    """Interactive recording session"""
    recorder = AudioRecorder()

    print("=== Audio Recorder ===")
    print("Commands:")
    print("  'start' - Start recording")
    print("  'stop'  - Stop recording")
    print("  'exit'  - Exit program")
    print()

    try:
        while True:
            command = input("Enter command: ").lower().strip()

            if command == 'start':
                if recorder.is_recording:
                    print("Already recording!")
                    continue

                filename = input("Enter filename (or press Enter for auto-name): ").strip()
                if not filename:
                    filename = None
                elif not filename.endswith('.wav'):
                    filename += '.wav'

                duration_input = input("Enter duration in seconds (or press Enter for manual stop): ").strip()
                duration = float(duration_input) if duration_input else None

                recorder.start_recording(filename=filename, duration=duration)

            elif command == 'stop':
                if not recorder.is_recording:
                    print("Not currently recording!")
                    continue
                recorder.stop_recording()

            elif command == 'exit':
                if recorder.is_recording:
                    recorder.stop_recording()
                break

            else:
                print("Unknown command!")

    except KeyboardInterrupt:
        print("\nExiting...")
        if recorder.is_recording:
            recorder.stop_recording()
    finally:
        recorder.close()


if __name__ == "__main__":
    # Example 1: Simple 5-second recording
     simple_record(duration=5, filename="test_recording_006.wav")

    # Example 2: Interactive recording session
    #interactive_recorder()