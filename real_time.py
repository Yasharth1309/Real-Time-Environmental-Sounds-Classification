import numpy as np
import sounddevice as sd
from utils.audio_processing import wav_to_mel
from utils.prediction import predict_class
import queue

# ====== REAL-TIME CONFIG ======
SAMPLE_RATE = 22050       # Must match your mel-spectrogram SR
CHUNK_DURATION = 1.0      # seconds
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)

# A queue to store real-time audio chunks
audio_q = queue.Queue()


def audio_callback(indata, frames, time, status):
    """
    Callback function called by sounddevice for every audio chunk.
    Puts audio into queue for processing.
    """
    if status:
        print("Status:", status)

    audio_chunk = indata[:, 0]  # use mono
    audio_q.put(audio_chunk.copy())


def start_real_time_stream():
    """
    Starts the microphone stream and yields real-time model predictions.
    """
    print("🎤 Microphone stream started… Listening...")

    # Start audio input stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        callback=audio_callback
    )
    stream.start()

    try:
        while True:
            if not audio_q.empty():
                chunk = audio_q.get()

                # ---- Convert raw audio → Mel Spectrogram ----
                mel = wav_to_mel(chunk, direct_array=True)

                if mel is None:
                    continue

                # ---- Predict top class ----
                pred_class, class_prob, full_probs = predict_class(mel)

                yield {
                    "label": pred_class,
                    "prob": float(class_prob),
                    "probs": full_probs,
                    "mel": mel.tolist()
                }

    except KeyboardInterrupt:
        print("\n🛑 Stopped listening.")
        stream.stop()
        stream.close()
