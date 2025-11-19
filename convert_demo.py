import librosa
import soundfile as sf
import numpy as np

INPUT = "assets/Demo.mp3"
OUTPUT = "assets/demo.wav"

TARGET_SR = 22050
DURATION = 4  # seconds

print("🎧 Loading MP3 with Librosa...")

audio, sr = librosa.load(INPUT, sr=TARGET_SR, mono=True)

required_samples = TARGET_SR * DURATION

# Ensure size = 4 seconds exactly
if len(audio) < required_samples:
    audio = np.pad(audio, (0, required_samples - len(audio)))
else:
    audio = audio[:required_samples]

sf.write(OUTPUT, audio, TARGET_SR)

print("✅ Created:", OUTPUT)
print("Audio shape:", audio.shape)
