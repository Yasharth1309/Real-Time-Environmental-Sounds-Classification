import streamlit as st
import numpy as np
import sounddevice as sd
import tempfile
import time

from utils.audio_processing import load_audio, wav_to_mel
from utils.visualization import plot_waveform, plot_mel_spectrogram, mel_to_image_array
from utils.prediction import (
    load_cnn_model,
    load_class_labels,
    predict_class,
    top_k_predictions
)

from real_time import start_real_time_stream


# ============================
# INITIAL SETUP
# ============================
st.set_page_config(page_title="Environmental Sound Detector", layout="wide")

st.title("🔊 Environmental Sound Classification – Real-Time App")

# Load model & labels once
@st.cache_resource
def load_resources():
    model = load_cnn_model("models/Environmental_Sound_Detection_CNN.h5")
    labels = load_class_labels("assets/classes.json")
    return model, labels

model, labels = load_resources()


# ============================
# SIDEBAR MENU
# ============================
st.sidebar.title("Navigation")
mode = st.sidebar.radio("Choose mode:", ["Upload Audio", "Record Audio", "Real-Time Detection"])


# ============================
# MODE 1 — UPLOAD AUDIO
# ============================
if mode == "Upload Audio":
    st.header("📁 Upload an audio file")

    audio_file = st.file_uploader("Upload WAV/MP3 audio", type=["wav", "mp3"])

    if audio_file:
        st.audio(audio_file)

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_file.read())
            tmp_path = tmp.name

        # Load audio
        raw_audio, sr = load_audio(tmp_path)
        mel = wav_to_mel(tmp_path)

        # Predict
        label, prob, full_probs = predict_class(mel, model, labels)

        st.subheader(f"Prediction: **{label}** ({prob * 100:.2f}%)")

        # Top 3 chart
        top3 = top_k_predictions(full_probs, labels)
        st.write("### Top 3 Predictions:")
        st.json(top3)

        # Waveform
        st.pyplot(plot_waveform(raw_audio))

        # Spectrogram
        st.pyplot(plot_mel_spectrogram(mel))


# ============================
# MODE 2 — RECORD AUDIO
# ============================
elif mode == "Record Audio":
    st.header("🎤 Record audio from your microphone")

    duration = st.slider("Select duration (seconds)", 1, 5, 3)

    if st.button("Start Recording"):
        st.write("Recording… Speak or play a sound…")
        sd.wait()

        recording = sd.rec(
            int(duration * 22050),
            samplerate=22050,
            channels=1,
            dtype="float32"
        )
        sd.wait()

        audio = recording[:, 0]

        st.audio(audio, sample_rate=22050)

        mel = wav_to_mel(audio, direct_array=True)
        label, prob, full_probs = predict_class(mel, model, labels)

        st.subheader(f"Prediction: **{label}** ({prob * 100:.2f}%)")

        top3 = top_k_predictions(full_probs, labels)
        st.json(top3)

        st.pyplot(plot_waveform(audio))
        st.pyplot(plot_mel_spectrogram(mel))


# ============================
# MODE 3 — REAL-TIME DETECTION
# ============================
elif mode == "Real-Time Detection":
    st.header("⏱ Real-Time Environmental Sound Detection")

    start_button = st.button("Start Listening")
    stop_button = st.button("Stop")

    status = st.empty()
    prediction_box = st.empty()
    waveform_box = st.empty()
    mel_box = st.empty()
    prob_chart = st.empty()

    if start_button:
        status.markdown("🟢 Listening to microphone…")

        for item in start_real_time_stream():
            label = item["label"]
            prob = item["prob"]
            mel = np.array(item["mel"])
            probs = item["probs"]

            prediction_box.subheader(
                f"🎧 Detected: **{label}**  ({prob*100:.1f}%)"
            )

            # Probabilities bar chart
            prob_chart.bar_chart(probs)

            # Spectrogram live
            mel_img = mel_to_image_array(mel)
            mel_box.image(mel_img, caption="Mel Spectrogram")

            if stop_button:
                status.markdown("🛑 Stopped.")
                break

            time.sleep(0.05)
