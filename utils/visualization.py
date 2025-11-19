import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display


def plot_waveform(audio, sr=22050):
    """
    Returns a matplotlib figure of the waveform.
    """
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(audio, color="skyblue")
    ax.set_title("Waveform")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")
    ax.set_xlim([0, len(audio)])
    plt.tight_layout()
    return fig


def plot_mel_spectrogram(mel, sr=22050, hop_length=512):
    """
    Returns a matplotlib figure of the Mel Spectrogram.
    Expects mel to be a *normalized* Mel spectrogram (0–1).
    """
    mel_db = mel * 80 - 80   # invert normalization → approx dB scale

    fig, ax = plt.subplots(figsize=(10, 4))
    img = ax.imshow(
        mel_db,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="magma"
    )

    ax.set_title("Mel Spectrogram")
    ax.set_xlabel("Time")
    ax.set_ylabel("Mel Bins")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")

    plt.tight_layout()
    return fig


def mel_to_image_array(mel):
    """
    Converts a Mel spectrogram (128x173) into a normalized RGB array
    for real-time visualization without matplotlib.
    """
    mel_norm = (mel - mel.min()) / (mel.max() - mel.min() + 1e-6)

    # Convert to 3-channel image
    img = np.stack([mel_norm, mel_norm, mel_norm], axis=-1)

    return (img * 255).astype(np.uint8)
