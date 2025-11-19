# utils/audio_processing.py
"""
Audio processing utilities for the Environmental Sound Detector project.

Contains:
- load_audio(path_or_buffer, sr=16000, duration=4.0)
- wav_to_mel(y_or_path, sr=16000, n_mels=128, hop_length=512)
- denoise(y, sr)
- spectrogram_to_image()
"""

from typing import Tuple, Union, Optional
import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import zoom  # Only import what we use


# Path to demo/test audio inside the project
DEMO_AUDIO_PATH = "env_sound_detector/assets/demo.wav"

# Default audio constants
DEFAULT_SR = 16000
DEFAULT_DURATION = 4.0  # seconds
DEFAULT_SAMPLES = int(DEFAULT_SR * DEFAULT_DURATION)


# ------------------------------------------------------------
# LOAD AUDIO
# ------------------------------------------------------------
def load_audio(path_or_buffer: Union[str, bytes, np.ndarray],
               sr: int = DEFAULT_SR,
               duration: float = DEFAULT_DURATION,
               mono: bool = True) -> Tuple[np.ndarray, int]:
    """Load audio and pad/trim to exact length."""

    target_samples = int(sr * duration)

    try:
        if isinstance(path_or_buffer, str):
            y, _ = librosa.load(path_or_buffer, sr=sr, mono=mono, duration=duration)
        else:
            try:
                y, file_sr = sf.read(path_or_buffer, dtype="float32")
                if mono and y.ndim > 1:
                    y = np.mean(y, axis=1)
                if file_sr != sr:
                    y = librosa.resample(y.astype(np.float32), orig_sr=file_sr, target_sr=sr)
            except:
                y, _ = librosa.load(path_or_buffer, sr=sr, mono=mono, duration=duration)
    except Exception as e:
        raise RuntimeError(f"Error loading audio: {e}")

    y = y.astype(np.float32)
    
    # Normalize audio to prevent clipping
    max_val = np.abs(y).max()
    if max_val > 0:
        y = y / max_val

    if y.shape[0] < target_samples:
        y = np.pad(y, (0, target_samples - len(y)), mode="constant")
    else:
        y = y[:target_samples]

    return y, sr


# ------------------------------------------------------------
# LIGHT NOISE REDUCTION
# ------------------------------------------------------------
def denoise(y: np.ndarray,
            sr: int = DEFAULT_SR,
            n_fft: int = 2048,
            hop_length: int = 512,
            n_std_thresh: float = 1.5,
            prop_decrease: float = 1.0) -> np.ndarray:
    """Simple spectral gating noise reduction."""

    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = np.abs(stft), np.angle(stft)

    noise_frames = max(1, int(0.5 * sr / hop_length))
    noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
    noise_std = np.std(magnitude[:, :noise_frames], axis=1, keepdims=True)

    threshold = noise_profile + n_std_thresh * noise_std
    mask = magnitude < threshold

    magnitude_clean = magnitude.copy()
    magnitude_clean[mask] *= (1.0 - prop_decrease)

    stft_clean = magnitude_clean * np.exp(1j * phase)
    y_clean = librosa.istft(stft_clean, hop_length=hop_length, length=len(y))

    return y_clean.astype(np.float32)


# ------------------------------------------------------------
# MEL SPECTROGRAM
# ------------------------------------------------------------
def wav_to_mel(y_or_path: Union[str, np.ndarray],
               sr: int = DEFAULT_SR,
               n_mels: int = 128,
               hop_length: int = 512,
               n_fft: int = 2048,
               duration: float = DEFAULT_DURATION,
               target_width: int = 173,
               denoise_before: bool = True) -> np.ndarray:
    """Convert audio → normalized Mel Spectrogram."""

    if isinstance(y_or_path, str):
        y, _ = load_audio(y_or_path, sr=sr, duration=duration)
    else:
        y = y_or_path.astype(np.float32)
        target_samples = int(sr * duration)
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)), mode="constant")
        else:
            y = y[:target_samples]

    if denoise_before:
        try:
            y = denoise(y, sr)
        except:
            pass

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels,
        n_fft=n_fft, hop_length=hop_length, power=2.0
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)

    if mel_norm.shape[1] < target_width:
        mel_norm = np.pad(mel_norm, ((0, 0), (0, target_width - mel_norm.shape[1])), mode="constant")
    else:
        mel_norm = mel_norm[:, :target_width]

    return mel_norm.astype(np.float32)


# ------------------------------------------------------------
# SPECTROGRAM → IMAGE
# ------------------------------------------------------------
def spectrogram_to_image(mel: np.ndarray,
                         resize: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Convert mel spectrogram → grayscale uint8 image."""

    mel_min, mel_max = mel.min(), mel.max()
    norm = (mel - mel_min) / (mel_max - mel_min + 1e-6)
    img = (norm * 255).astype(np.uint8)

    if resize:
        h, w = img.shape
        new_h, new_w = resize
        zoom_factors = (new_h / h, new_w / w)
        img = zoom(img, zoom_factors, order=1).astype(np.uint8)

    return img[..., np.newaxis]
