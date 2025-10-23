# quick_test.py
import numpy as np
import librosa
import tensorflow as tf
import os


def test_with_audio_file():
    """Test the model with a known trigger word audio file"""
    model_path = "models/best_model.h5"
    audio_path = "data/trigger/test_1_original.wav"  # Change to your actual file

    if not os.path.exists(model_path):
        print("❌ Model not found!")
        return

    if not os.path.exists(audio_path):
        print("❌ Test audio file not found!")
        print("Please provide a known trigger word audio file")
        return

    # Load model
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded")

    # Load and process audio
    audio, sr = librosa.load(audio_path, sr=22050)

    # Ensure 5 seconds
    target_length = 22050 * 5
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
    else:
        audio = audio[:target_length]

    # Create mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=128, hop_length=512, n_fft=2048, fmax=8000
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min())

    # Predict
    mel_spec_ready = mel_spec_db[np.newaxis, ..., np.newaxis]
    prediction = model.predict(mel_spec_ready, verbose=0)

    print(f"🎯 Prediction for '{os.path.basename(audio_path)}': {prediction[0][0]:.3f}")

    if prediction[0][0] > 0.55:
        print("✅ Model would detect this as TRIGGER WORD")
    else:
        print("❌ Model would NOT detect this as trigger word")


if __name__ == "__main__":
    test_with_audio_file()