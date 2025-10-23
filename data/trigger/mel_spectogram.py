import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

import data.trigger as trigger
# === Load your audio file ===
# Replace this path with your own .wav file
audio_path = "test_1_original.wav"

# Load audio (sr=None keeps the original sample rate)
y, sr = librosa.load(audio_path, sr=None)

# === Compute Mel Spectrogram ===
n_fft = 2048         # length of the FFT window
hop_length = 512     # number of samples between successive frames
n_mels = 128         # number of Mel bands

mel_spectrogram = librosa.feature.melspectrogram(
    y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
)

# Convert to dB (log scale)
mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)

# === Display ===
plt.figure(figsize=(10, 4))
librosa.display.specshow(
    mel_spectrogram_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="mel",
    cmap="magma"
)
plt.title("Mel Spectrogram")
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.show()
